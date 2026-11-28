/**
 * Fitting several models at once, in workers.
 *
 * An ensemble's members, or cross-validation's folds, are independent fits.
 * `fitMany` runs them in a pool of workers when the environment has them,
 * and in this thread otherwise, with the same result either way: each model
 * crosses as its JSON (which rebuilds it exactly, random generator included),
 * is fitted by the same code, and comes back with its parameters, its target
 * scaling and its generator's position. A model fitted in a worker is bit for
 * bit the model `model.fit` would have made here.
 *
 * Where it runs: Node (worker_threads), Deno, Bun and browsers (Web Workers,
 * from the page or from inside a worker). A worker imports nn from the URL
 * this module was loaded from, so nn from a CDN, a file or node_modules works
 * without a separate worker file: in a browser the worker is a small `blob:`
 * module that imports that URL, which keeps the page's origin. A bundler
 * that inlines nn into an application chunk changes that URL; such an
 * application passes `workerModule`, the URL of a module that exports nn's
 * `serveWorker` (nn's own entry, for instance).
 *
 * Functions do not travel between threads, so the fit options' functions
 * stay where they are and the worker asks for them. Callbacks, `onEpochEnd`,
 * metrics and `onCheckpoint` run in the calling thread, on its copy of the
 * model, at the moment the fit reaches them; the worker waits for the answer
 * (a stop, a new learning rate, changed weights) and goes on, so the order of
 * events is the one-thread order. The built-in callbacks (`earlyStopping`,
 * `modelCheckpoint`) are rebuilt in the worker instead, and their final state
 * copied back. An abort signal is relayed. Code a model needs inside the fit
 * (a custom layer, a lambda, a custom loss) has to exist in the worker: a
 * `setup` module, imported by every worker, registers it there as the
 * calling thread did.
 */

import { BUILT_IN_CALLBACK, earlyStopping, modelCheckpoint } from './callbacks.js';
import { RELAY, RELAY_TO } from './fit.js';
import { BUILT_IN_LAYERS, fromJSON } from './serialize.js';

const isDeno = typeof globalThis.Deno !== 'undefined';
const isNode = !isDeno && typeof globalThis.process !== 'undefined' && globalThis.process.versions?.node != null;
// Set in fitMany's own workers. A worker imports nn's URL; when a bundler has
// inlined nn into an application's chunk, that runs the application too, and
// a fitMany at its top level must not start workers of its own from there.
const IN_FIT_WORKER = Symbol.for('@tangent.to/nn.fitWorker');
// A specifier in a variable, so bundlers for the browser leave it alone.
const WORKER_THREADS = 'node:worker_threads';
const REBUILD = { earlyStopping, modelCheckpoint };
// The fit options that may hold functions, handled one by one below.
const RELAYED = ['callbacks', 'onEpochEnd', 'onCheckpoint', 'metrics', 'signal'];

/** How many workers 'auto' means: the cores but one, at least one. */
function cores() {
  const n = globalThis.navigator?.hardwareConcurrency;
  return Math.max(1, (Number.isInteger(n) ? n : 2) - 1);
}

/** Whether this environment can start a worker at all. */
function canSpawn() {
  return isNode || typeof globalThis.Worker === 'function';
}

/**
 * Start a worker that imports `entry`, then the `setup` modules, and calls
 * the entry's `serveWorker`. Returns `{ post, terminate }` and calls
 * `onMessage(data)` / `onError(error)`.
 */
async function spawn(entry, setup, onMessage, onError) {
  const source = `globalThis[Symbol.for('@tangent.to/nn.fitWorker')] = true;
import(${JSON.stringify(entry)}).then(async (m) => {
  if (typeof m.serveWorker !== 'function') throw new Error(${JSON.stringify(`${entry} does not export serveWorker`)});
  for (const url of ${JSON.stringify(setup)}) await import(url);
  return m.serveWorker();
});`;
  if (isNode) {
    const { Worker } = await import(WORKER_THREADS);
    // An eval worker is a script; its dynamic import loads nn as a module.
    const w = new Worker(source, { eval: true });
    w.on('message', onMessage);
    w.on('error', onError);
    w.on('exit', (code) => { if (code !== 0) onError(new Error(`a worker exited with code ${code}`)); });
    return { post: (m) => w.postMessage(m), terminate: () => w.terminate() };
  }
  const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
  const w = new globalThis.Worker(url, { type: 'module' });
  w.onmessage = (e) => onMessage(e.data);
  w.onerror = (e) => {
    e.preventDefault?.();
    onError(new Error(e.message || 'a worker failed to start'));
  };
  return {
    post: (m) => w.postMessage(m),
    terminate: () => {
      w.terminate();
      URL.revokeObjectURL(url);
    },
  };
}

/** The methods a callback has, of those fit calls. */
const methodsOf = (cb) => ['onEpochEnd', 'onTrainEnd', 'getState', 'setState'].filter((m) => typeof cb[m] === 'function');

/**
 * A job's fit options as a worker receives them: the plain options as they
 * are, and in place of each function a description of what stands in for it.
 */
function encodeOptions(options) {
  const plain = {};
  for (const [k, v] of Object.entries(options)) if (!RELAYED.includes(k)) plain[k] = v;
  const encoded = { plain };
  if (options.callbacks) {
    encoded.callbacks = options.callbacks.map((cb, i) => {
      const built = cb[BUILT_IN_CALLBACK];
      return built ? { rebuild: built.type, config: built.config, state: cb.getState() } : { relay: i, methods: methodsOf(cb) };
    });
  }
  if (options.onEpochEnd) encoded.onEpochEnd = true;
  if (options.onCheckpoint) encoded.onCheckpoint = true;
  if (options.metrics) encoded.metrics = Object.keys(options.metrics);
  if (options.signal) encoded.aborted = options.signal.aborted;
  return encoded;
}

/** The worker's fit options, with stand-ins that ask the calling thread. */
function decodeOptions(encoded, ask, abort) {
  const options = { ...encoded.plain, [RELAY_TO]: ask, signal: abort.signal };
  if (encoded.callbacks) {
    options.callbacks = encoded.callbacks.map((c) => {
      if (!c.rebuild) return { [RELAY]: c.relay, methods: c.methods };
      const cb = REBUILD[c.rebuild](c.config);
      cb.setState(c.state);
      return cb;
    });
  }
  if (encoded.onEpochEnd) options.onEpochEnd = { [RELAY]: 'onEpochEnd', methods: ['onEpochEnd'] };
  if (encoded.onCheckpoint) options.onCheckpoint = { [RELAY]: 'onCheckpoint', methods: ['onCheckpoint'] };
  if (encoded.metrics) options.metrics = { [RELAY]: 'metrics', names: encoded.metrics, methods: ['compute'] };
  if (encoded.aborted) abort.abort();
  return options;
}

/**
 * The worker's side: answer `{ id, job }` with `{ id, result }` or
 * `{ id, error }`, asking the calling thread with `{ id, ask, seq }` and
 * taking `{ id, seq, reply }` and `{ abort: id }`. Exported for the worker,
 * which imports nn and calls it; not for use otherwise.
 */
export async function serveWorker() {
  let post;
  let listen;
  if (isNode) {
    const { parentPort } = await import(WORKER_THREADS);
    post = (m) => parentPort.postMessage(m);
    listen = (f) => parentPort.on('message', f);
  } else {
    post = (m) => globalThis.postMessage(m);
    listen = (f) => globalThis.addEventListener('message', (e) => f(e.data));
  }
  const waiting = new Map();
  const aborts = new Map();
  let seq = 0;
  listen(async (msg) => {
    if (msg.reply !== undefined) {
      waiting.get(msg.seq)?.(msg.reply);
      waiting.delete(msg.seq);
      return;
    }
    if (msg.abort !== undefined) {
      aborts.get(msg.abort)?.abort();
      return;
    }
    const { id, job } = msg;
    try {
      const abort = new AbortController();
      aborts.set(id, abort);
      const ask = (request) => new Promise((resolve) => {
        const n = seq++;
        waiting.set(n, resolve);
        post({ id, seq: n, ask: request });
      });
      const options = decodeOptions(job.options, ask, abort);
      const model = fromJSON(job.model);
      // fromJSON leaves the generator where building the model leaves it; the
      // model may have drawn since (an earlier fit, Monte Carlo predictions).
      model.rng.setState(job.rng);
      const history = await model.fit(job.X, job.y, options);
      const states = (options.callbacks ?? []).map((cb) => (cb[RELAY] === undefined ? cb.getState() : null));
      post({ id, result: { params: model.toJSON().params, yStats: model.yStats, rng: model.rng.getState(), history, states } });
    } catch (e) {
      post({ id, error: e?.stack || String(e) });
    } finally {
      aborts.delete(id);
    }
  });
  post({ ready: true });
}

/**
 * Run a worker's request in the calling thread, on the job's model and with
 * the job's own functions, and say what changed.
 */
function answer(job, request) {
  const { model, options } = job;
  model.setParams(request.params);
  model.yStats = request.yStats;
  let stop = null;
  const ctx = { model, optimizerOptions: request.optimizerOptions, stop: (why = 'stopped by a callback') => { stop = why; } };
  const { target, method, args } = request;
  let value;
  if (target === 'metrics') {
    const [yTrue, pred] = args;
    value = Object.fromEntries(Object.entries(options.metrics).map(([k, fn]) => [k, fn(yTrue, pred)]));
  } else if (target === 'onCheckpoint') {
    options.onCheckpoint(...args);
  } else {
    const owner = target === 'onEpochEnd' ? { onEpochEnd: options.onEpochEnd } : options.callbacks[target];
    const withCtx = method === 'onEpochEnd' || method === 'onTrainEnd';
    value = owner[method](...args, ...(withCtx ? [ctx] : []));
  }
  return { stop, optimizerOptions: ctx.optimizerOptions, params: model.getParams(), value };
}

/** Why a job cannot go to a worker, or null. */
function cannotCross(model, options, setup) {
  const json = model.toJSON();
  if (!setup.length) {
    const advice = ': register it in a setup module (fitMany\'s setup option)';
    if (json.options.loss === null) return `the model has an unregistered custom loss${advice}, with nn.registerLoss`;
    const types = [];
    const walk = (l) => {
      types.push(l.type);
      if (l.inner) walk(l.inner);
    };
    json.layers.forEach(walk);
    if (types.includes('lambda')) return `the model has a lambda layer${advice}, with nn.registerLambda`;
    const custom = types.find((t) => !BUILT_IN_LAYERS.has(t));
    if (custom) return `the model has a custom layer ("${custom}")${advice}, with nn.registerLayer`;
  } else if (json.options.loss === null) {
    return 'the model has a custom loss that is not registered by name: register it with nn.registerLoss, here and in the setup module';
  }
  const plain = {};
  for (const [k, v] of Object.entries(options)) if (!RELAYED.includes(k)) plain[k] = v;
  const fn = notCloneable(plain);
  if (fn) return `the fit options hold a value a worker cannot receive (${fn})`;
  return null;
}

/** The path to the first value structured cloning would refuse or change, or null. */
function notCloneable(v, path = 'options') {
  if (v === null || typeof v !== 'object') return typeof v === 'function' || typeof v === 'symbol' ? path : null;
  if (ArrayBuffer.isView(v)) return null;
  const proto = Object.getPrototypeOf(v);
  if (!Array.isArray(v) && proto !== Object.prototype && proto !== null) return path;
  for (const [k, x] of Object.entries(v)) {
    const found = notCloneable(x, `${path}.${k}`);
    if (found) return found;
  }
  return null;
}

/** Write a worker's result into the model and the built-in callbacks it was fitted for. */
function apply(job, { params, yStats, rng, states }) {
  job.model.setParams(params);
  job.model.yStats = yStats;
  job.model.rng.setState(rng);
  (job.options?.callbacks ?? []).forEach((cb, i) => {
    if (states[i] !== null) cb.setState(states[i]);
  });
}

/**
 * Fit several models, each on its own data: `model.fit(X, y, options)` for
 * every job, in workers when there are more than one and the environment
 * has them. Each model is fitted in place, exactly as `model.fit` would fit
 * it, and the histories come back in the jobs' order.
 *
 * A job's callbacks, `onEpochEnd`, metrics and `onCheckpoint` run in the
 * calling thread, where they were written, in the order a one-thread fit
 * calls them; `ctx.model` there is the job's model holding the worker's
 * current weights, and what a callback changes (`ctx.stop`, the learning
 * rate, the weights) goes back to the worker. Give each job its own callback
 * objects. A model with a custom layer, a lambda or a custom loss needs the
 * code in the workers too: `setup` lists modules every worker imports first,
 * which import nn from the same URL and register it (`registerLayer`,
 * `registerLambda`, `registerLoss`); the calling thread registers it as well.
 *
 * @param {{ model: import('./model.js').Model, X: Array, y: Array, options?: Object }[]} jobs
 * @param {Object} [config]
 * @param {number|'auto'} [config.workers=1] - how many workers; 'auto' is the cores but one.
 *   With 1, or where no worker can start, the fits run here, one after
 *   another. A job a worker cannot take (custom code without a setup module,
 *   an option that cannot be sent) is refused when a number above 1 was
 *   asked for, and runs here with 'auto'.
 * @param {string|URL|Array<string|URL>} [config.setup] - modules every worker imports before fitting
 * @param {string|URL} [config.workerModule] - the module a worker imports, which must export
 *   `serveWorker`; nn's own URL by default
 * @returns {Promise<Object[]>} the histories, in the jobs' order; the array's
 *   `workers` property is the number of workers that ran (0 when every fit
 *   ran in this thread)
 */
export async function fitMany(jobs, { workers = 1, setup = [], workerModule } = {}) {
  if (!Array.isArray(jobs)) throw new Error('fitMany: jobs must be an array of { model, X, y, options }');
  jobs.forEach((j, i) => {
    if (!j || typeof j.model?.fit !== 'function') throw new Error(`fitMany: job ${i} needs a model`);
  });
  const auto = workers === 'auto';
  if (!auto && !(Number.isInteger(workers) && workers >= 1)) throw new Error(`fitMany: workers must be a positive integer or 'auto', got ${workers}`);
  const modules = (Array.isArray(setup) ? setup : [setup]).map(String);
  const count = Math.min(auto ? cores() : workers, jobs.length);
  const here = (j) => j.model.fit(j.X, j.y, j.options ?? {});
  if (count <= 1 || !canSpawn() || globalThis[IN_FIT_WORKER]) {
    const out = [];
    for (const j of jobs) out.push(await here(j));
    return Object.assign(out, { workers: 0 });
  }

  const remote = [];
  const local = [];
  jobs.forEach((j, i) => {
    const why = cannotCross(j.model, j.options ?? {}, modules);
    if (why && !auto) throw new Error(`fitMany: job ${i} cannot run in a worker: ${why}. Or use workers: 'auto', which fits such jobs here.`);
    (why ? local : remote).push(i);
  });
  const histories = new Array(jobs.length);
  const entry = String(workerModule ?? import.meta.url);
  const size = Math.min(count, remote.length);
  await Promise.all([
    runPool(entry, modules, size, remote, jobs, histories),
    (async () => { for (const i of local) histories[i] = await here(jobs[i]); })(),
  ]);
  return Object.assign(histories, { workers: size });
}

/** Run the jobs `indices` on `size` workers, each taking the next job when it is free. */
async function runPool(entry, setup, size, indices, jobs, histories) {
  if (indices.length === 0) return;
  const queue = indices.slice();
  const pool = [];
  const unlisten = [];
  try {
    await new Promise((resolve, reject) => {
      let pending = queue.length;
      let failed = false;
      const fail = (e) => {
        if (failed) return;
        failed = true;
        reject(e);
      };
      const next = (w) => {
        if (failed) return;
        const i = queue.shift();
        if (i === undefined) return;
        const { model, X, y, options = {} } = jobs[i];
        const signal = options.signal;
        if (signal && !signal.aborted) {
          const onAbort = () => w.post({ abort: i });
          signal.addEventListener('abort', onAbort, { once: true });
          unlisten.push(() => signal.removeEventListener('abort', onAbort));
        }
        w.post({ id: i, job: { model: model.toJSON(), rng: model.rng.getState(), X, y, options: encodeOptions(options) } });
      };
      const start = async () => {
        const w = {};
        const handle = await spawn(entry, setup, (msg) => {
          if (msg.ready) return next(w);
          if (msg.ask) {
            let reply;
            try {
              reply = answer(jobs[msg.id], msg.ask);
            } catch (e) {
              return fail(e);
            }
            return w.post({ id: msg.id, seq: msg.seq, reply });
          }
          if (msg.error) return fail(new Error(`fitMany: job ${msg.id} failed in a worker:\n${msg.error}`));
          apply(jobs[msg.id], msg.result);
          histories[msg.id] = msg.result.history;
          if (--pending === 0) resolve();
          else next(w);
        }, (e) => fail(new Error(`fitMany: a worker failed (${e.message}). If nn is bundled into an application, ` +
          'pass workerModule: the URL of a module that exports serveWorker from @tangent.to/nn.')));
        Object.assign(w, handle);
        pool.push(w);
      };
      Promise.all(Array.from({ length: size }, start)).catch(fail);
    });
  } finally {
    for (const w of pool) w.terminate?.();
    for (const f of unlisten) f();
  }
}
