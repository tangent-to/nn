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
 * from the page or from inside a worker). In a browser a worker first starts
 * from `./worker.js` next to this module, written as
 * `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`,
 * the form Vite and webpack (and by its documentation Parcel) build into a worker file
 * of its own; where that cannot start (nn served from another origin, as a
 * CDN serves it), the worker is a small `blob:` module importing the URL
 * this module was loaded from, which keeps the page's origin. Node and Deno
 * start that one directly. An application can also start its own workers,
 * with `createWorker`.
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
 * calling thread did. Jobs sharing a model or a stateful function run one
 * after another, in their order, so that what is shared sees the one-thread
 * sequence.
 */

import * as grad from '@tangent.to/grad';
import { BUILT_IN_CALLBACK, STATELESS_CALLBACK, earlyStopping, modelCheckpoint } from './callbacks.js';
import { RELAY, RELAY_TO, gatherBatch } from './fit.js';
import * as nnModule from './index.js';
import { BUILT_IN_LAYERS, fromJSON } from './serialize.js';

const isDeno = typeof globalThis.Deno !== 'undefined';
const isNode = !isDeno && typeof globalThis.process !== 'undefined' && globalThis.process.versions?.node != null;
// Set in fitMany's own workers. A worker imports nn's URL; when a bundler has
// inlined nn into an application's chunk, that runs the application too, and
// a fitMany at its top level must not start workers of its own from there.
const IN_FIT_WORKER = Symbol.for('@tangent.to/nn.fitWorker');
// On a fit job's options in a fitMany worker: that fit, not code an import
// ran, may start workers of its own (`fit`'s `workers`).
const NESTED = Symbol.for('@tangent.to/nn.nestedWorkers');
// A specifier in a variable, so bundlers for the browser leave it alone.
const WORKER_THREADS = 'node:worker_threads';
const REBUILD = { earlyStopping, modelCheckpoint };

/** A new `earlyStopping` or `modelCheckpoint` like `cb`, with fresh state; any other callback as it is. @private */
export function freshCallback(cb) {
  const built = cb?.[BUILT_IN_CALLBACK];
  return built ? REBUILD[built.type](built.config) : cb;
}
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

/** A Web Worker or a worker_threads Worker as `{ post, terminate }`, its messages to `onMessage`. */
function connect(w, onMessage, onError, cleanup) {
  if (typeof w.on === 'function') {
    w.on('message', onMessage);
    w.on('error', onError);
    w.on('exit', (code) => { if (code !== 0) onError(new Error(`a worker exited with code ${code}`)); });
  } else {
    w.onmessage = (e) => onMessage(e.data);
    w.onerror = (e) => {
      e.preventDefault?.();
      onError(new Error(e.message || 'the browser gives no reason'));
    };
  }
  return {
    post: (m) => w.postMessage(m),
    terminate: () => {
      w.terminate();
      cleanup?.();
    },
  };
}

/**
 * Start a worker with `make()` and wait until it serves: resolves with
 * `{ post, terminate }` once the worker says it is ready, its later messages
 * going to `onMessage`; rejects if it fails before.
 */
function open(make, onMessage, onError) {
  return new Promise((resolve, reject) => {
    let ready = false;
    let handle = null;
    Promise.resolve().then(make).then(({ worker, cleanup }) => {
      handle = connect(worker, (msg) => {
        if (ready) return onMessage(msg);
        if (msg?.ready) {
          ready = true;
          resolve(handle);
        }
      }, (e) => {
        if (ready) return onError(e);
        handle.terminate();
        reject(e);
      }, cleanup);
    }).catch(reject);
  });
}

/** The source of a worker that imports `entry` and serves. */
const bootstrap = (entry) => `globalThis[Symbol.for('@tangent.to/nn.fitWorker')] = true;
import(${JSON.stringify(entry)}).then((m) => {
  if (typeof m.serveWorker !== 'function') throw new Error(${JSON.stringify(`${entry} does not export serveWorker`)});
  return m.serveWorker();
});`;

/** A module worker from a `blob:` URL: the page's origin, whatever origin `entry` has. */
function blobWorker(entry) {
  const url = URL.createObjectURL(new Blob([bootstrap(entry)], { type: 'text/javascript' }));
  return { worker: new globalThis.Worker(url, { type: 'module' }), cleanup: () => URL.revokeObjectURL(url) };
}

// Set once ./worker.js has failed to start here (nn served from another origin).
let ownWorkerFails = false;

/**
 * Start a serving worker, the first way that works: the application's
 * `createWorker`; in Node an eval worker importing `entry`; in a browser
 * nn's own ./worker.js (which bundlers see), then a `blob:` module importing
 * `entry`.
 */
async function spawn({ entry, chosen, createWorker }, onMessage, onError) {
  if (createWorker) return open(async () => ({ worker: await createWorker() }), onMessage, onError);
  if (isNode) {
    const { Worker } = await import(/* webpackIgnore: true */ /* @vite-ignore */ WORKER_THREADS);
    // An eval worker is a script; its dynamic import loads nn as a module.
    return open(() => ({ worker: new Worker(bootstrap(entry), { eval: true }) }), onMessage, onError);
  }
  if (!chosen && !isDeno && !ownWorkerFails) {
    try {
      // This exact form, so that bundlers build ./worker.js as a worker.
      return await open(() => ({ worker: new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }) }), onMessage, onError);
    } catch {
      ownWorkerFails = true;
    }
  }
  return open(() => blobWorker(entry), onMessage, onError);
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
 * Import the setup modules; one whose default export is a function is
 * called with this worker's `{ nn, grad }`, so its code needs no imports of
 * its own and uses the very copies the worker fits with.
 */
async function loadSetup(urls) {
  for (const url of urls) {
    const m = await import(/* webpackIgnore: true */ /* @vite-ignore */ url);
    if (typeof m.default === 'function') await m.default({ nn: nnModule.default, grad });
  }
}

/**
 * Serve nn's worker jobs (`fitMany`, `fit` with `workers`) in a worker of
 * your own: call it in the module `createWorker` starts, after registering
 * your custom code. nn's worker.js calls it too.
 *
 * The protocol: it says `{ ready }`, takes `{ setup }` and says `{ loaded }`
 * (or `{ failed }`), then answers each `{ id, job }` with `{ id, result }` or
 * `{ id, error }`, asking the calling thread with `{ id, ask, seq }` and
 * taking `{ id, seq, reply }` and `{ abort: id }`.
 * @returns {Promise<void>}
 * @example
 * // fit-worker.js, started by createWorker
 * import nn, { serveWorker } from '@tangent.to/nn';
 * import register from './layers.js';
 * register({ nn, grad: nn.grad });
 * serveWorker();
 */
export async function serveWorker() {
  globalThis[IN_FIT_WORKER] = true;
  let post;
  let listen;
  if (isNode) {
    const { parentPort } = await import(/* webpackIgnore: true */ /* @vite-ignore */ WORKER_THREADS);
    post = (m, transfer) => parentPort.postMessage(m, transfer);
    listen = (f) => parentPort.on('message', f);
  } else {
    post = (m, transfer) => globalThis.postMessage(m, transfer);
    listen = (f) => globalThis.addEventListener('message', (e) => f(e.data));
  }
  const waiting = new Map();
  const aborts = new Map();
  let seq = 0;
  let shard = null;
  listen(async (msg) => {
    if (msg.shard !== undefined) {
      try {
        if (msg.shard === 'start') shard = startShard(msg);
        else post(...stepShard(shard, msg));
      } catch (e) {
        post({ shard: 'error', error: e?.stack || String(e) });
      }
      return;
    }
    if (msg.setup !== undefined) {
      try {
        await loadSetup(msg.setup);
        post({ loaded: true });
      } catch (e) {
        post({ failed: e?.stack || String(e) });
      }
      return;
    }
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
      const options = { ...decodeOptions(job.options, ask, abort), [NESTED]: true };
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

  /** A shard worker's model, compiled objective and training rows, for the whole fit. */
  function startShard({ model: json, feed, constants }) {
    const model = fromJSON(json);
    const state = { model, step: model.compiled('train'), feed, constants };
    post({ shard: 'started' });
    return state;
  }
}

/**
 * One shard of a batch: the objective and its gradient on rows `rows` of the
 * training feed, with the calling thread's noise and parameters. The
 * gradient's arrays are the plan's copies, fresh each call, so they are
 * transferred, not copied. @returns {[Object, ArrayBuffer[]]} the reply and what it transfers
 */
function stepShard({ model, step, feed, constants }, { params, rows, noise }) {
  for (const [k, v] of Object.entries(params)) model.params[k].data.set(v);
  const { value, gradient } = step(model.params, { ...gatherBatch(feed, rows), ...noise, ...constants });
  const out = {};
  for (const k of Object.keys(params)) out[k] = gradient[k].data;
  return [{ shard: 'done', value, gradient: out }, Object.values(out).map((g) => g.buffer)];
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
function cannotCross(model, options, hasCode) {
  const json = model.toJSON();
  if (!hasCode) {
    const advice = ': register it in a setup module (the setup option) or a worker of your own (createWorker)';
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
 * The jobs in chains that must run one after another, each in the jobs'
 * order: jobs sharing a model (the second fit continues the first), a
 * callback object, an `onEpochEnd` or an `onCheckpoint` function. In one
 * thread such a thing sees every call of the first job, then of the next;
 * a chain keeps that sequence. Metrics are pure by contract and
 * `learningRateScheduler` keeps no state, so sharing them chains nothing.
 * The chains come in the order of their first job.
 */
export function chains(jobs) {
  const root = jobs.map((_, i) => i);
  const find = (i) => (root[i] === i ? i : (root[i] = find(root[i])));
  const first = new Map();
  jobs.forEach((j, i) => {
    const o = j.options ?? {};
    const shared = [j.model, o.onEpochEnd, o.onCheckpoint, ...(o.callbacks ?? []).filter((cb) => !cb?.[STATELESS_CALLBACK])];
    for (const x of shared) {
      if (x === null || (typeof x !== 'object' && typeof x !== 'function')) continue;
      if (first.has(x)) root[find(i)] = find(first.get(x));
      else first.set(x, i);
    }
  });
  const out = new Map();
  jobs.forEach((_, i) => {
    const r = find(i);
    if (!out.has(r)) out.set(r, []);
    out.get(r).push(i);
  });
  return [...out.values()].sort((a, b) => a[0] - b[0]);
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
 * rate, the weights) goes back to the worker. Jobs that share a model, a
 * callback object, an `onEpochEnd` or an `onCheckpoint` function fit one
 * after another in the same worker, in their order, so the shared thing sees
 * what it sees in one thread; give each job its own to fit them at once.
 * Metrics are pure by contract and shared freely.
 *
 * A model with a custom layer, a lambda or a custom loss needs the code in
 * the workers too, registered there under the same name (`registerLayer`,
 * `registerLambda`, `registerLoss`) as in the calling thread. `setup` lists
 * modules every worker imports first; one whose default export is a
 * function is called with the worker's `{ nn, grad }`, so its code uses
 * the worker's own copies and needs no imports. Or `createWorker` starts
 * the application's own worker module, which imports its code and calls
 * `serveWorker()`: the way for an application whose bundler builds that
 * module, with everything it imports.
 *
 * @param {{ model: import('./model.js').Model, X: Array<any>, y: Array<any>, options?: Parameters<import('./model.js').Model['fit']>[2] }[]} jobs -
 *   each a model, its data and its `fit` options
 * @param {Object} [config]
 * @param {number|'auto'} [config.workers=1] - how many workers; 'auto' is the cores but one.
 *   With 1, or where no worker can start, the fits run here, one after
 *   another. A job a worker cannot take (custom code without a setup module,
 *   an option that cannot be sent) is refused when a number above 1 was
 *   asked for, and runs here with 'auto'.
 * @param {string|URL|Array<string|URL>} [config.setup] - modules every worker imports before fitting
 * @param {() => (Worker|Promise<Worker>)} [config.createWorker] - starts one worker (a Web
 *   Worker, or a worker_threads Worker in Node) whose module calls nn's `serveWorker()`
 * @param {string|URL} [config.workerModule] - the module a worker imports, which must export
 *   `serveWorker`; nn's own URL by default
 * @returns {Promise<Array<Awaited<ReturnType<import('./model.js').Model['fit']>>> & { workers: number }>}
 *   the histories, in the jobs' order; the array's `workers` property is the
 *   number of workers that ran (0 when every fit ran in this thread)
 * @example
 * const jobs = folds.map((f) => ({ model: template.clone(), X: f.X, y: f.y, options: { epochs: 50 } }));
 * const histories = await nn.fitMany(jobs, { workers: 'auto' });
 */
export async function fitMany(jobs, { workers = 1, setup = [], workerModule, createWorker } = {}) {
  if (!Array.isArray(jobs)) throw new Error('fitMany: jobs must be an array of { model, X, y, options }');
  jobs.forEach((j, i) => {
    if (!j || typeof j.model?.fit !== 'function') throw new Error(`fitMany: job ${i} needs a model`);
  });
  const auto = workers === 'auto';
  if (!auto && !(Number.isInteger(workers) && workers >= 1)) throw new Error(`fitMany: workers must be a positive integer or 'auto', got ${workers}`);
  if (createWorker !== undefined && typeof createWorker !== 'function') throw new Error('fitMany: createWorker must be a function that starts a worker');
  const modules = (Array.isArray(setup) ? setup : [setup]).map(String);
  const groups = chains(jobs);
  const count = Math.min(auto ? cores() : workers, groups.length);
  const here = (j) => j.model.fit(j.X, j.y, j.options ?? {});
  if (count <= 1 || (!createWorker && !canSpawn()) || globalThis[IN_FIT_WORKER]) {
    const out = [];
    for (const j of jobs) out.push(await here(j));
    return Object.assign(out, { workers: 0 });
  }

  const remote = [];
  const local = [];
  for (const g of groups) {
    let why = null;
    for (const i of g) {
      why = cannotCross(jobs[i].model, jobs[i].options ?? {}, modules.length > 0 || Boolean(createWorker));
      if (why && !auto) throw new Error(`fitMany: job ${i} cannot run in a worker: ${why}. Or use workers: 'auto', which fits such jobs here.`);
      if (why) break;
    }
    // A chain stays together: one job that must fit here keeps the others here too.
    (why ? local : remote).push(g);
  }
  const histories = new Array(jobs.length);
  const how = { entry: String(workerModule ?? import.meta.url), chosen: workerModule !== undefined, createWorker };
  const size = Math.min(count, remote.length);
  await Promise.all([
    runPool(how, modules, size, remote, jobs, histories),
    (async () => { for (const g of local) for (const i of g) histories[i] = await here(jobs[i]); })(),
  ]);
  return Object.assign(histories, { workers: size });
}

/** Run the chains on `size` workers, each taking the next chain when it is free. */
async function runPool(how, setup, size, groups, jobs, histories) {
  if (groups.length === 0) return;
  const queue = groups.map((g) => g.slice());
  const pool = [];
  const unlisten = [];
  try {
    await new Promise((resolve, reject) => {
      let pending = groups.reduce((a, g) => a + g.length, 0);
      let failed = false;
      const fail = (e) => {
        if (failed) return;
        failed = true;
        reject(e);
      };
      const next = (w) => {
        if (failed) return;
        if (!w.chain?.length) w.chain = queue.shift();
        const i = w.chain?.shift();
        if (i === undefined) return;
        // Sent now, not before: a chain's next job starts from what the one before left.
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
        let handle;
        try {
          handle = await spawn(how, (msg) => {
            if (msg.loaded) return next(w);
            if (msg.failed) return fail(new Error(`fitMany: a setup module failed in a worker:\n${msg.failed}`));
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
          }, (e) => fail(new Error(`fitMany: a worker failed (${e.message})`)));
        } catch (e) {
          throw new Error(`fitMany: a worker failed to start (${e.message}). An application whose bundler does not build ` +
            'nn\'s worker can start its own with createWorker (see fitMany).');
        }
        Object.assign(w, handle);
        pool.push(w);
        w.post({ setup });
      };
      Promise.all(Array.from({ length: size }, start)).catch(fail);
    });
  } finally {
    for (const w of pool) w.terminate?.();
    for (const f of unlisten) f();
  }
}

/**
 * How many workers a data-parallel `fit` uses: 1 for none asked (the
 * one-thread loop), 0 when more were asked but none can start here (no
 * workers in this environment, or code an import ran inside an nn worker),
 * which fits in this thread too.
 * @private
 */
export function shardWorkers(options) {
  const { workers = 1, createWorker } = options;
  if (workers !== 'auto' && !(Number.isInteger(workers) && workers >= 1)) throw new Error(`fit: workers must be a positive integer or 'auto', got ${workers}`);
  if (createWorker !== undefined && typeof createWorker !== 'function') throw new Error('fit: createWorker must be a function that starts a worker');
  const count = workers === 'auto' ? cores() : workers;
  if (count <= 1) return 1;
  if ((!createWorker && !canSpawn()) || (globalThis[IN_FIT_WORKER] && !options[NESTED])) return 0;
  return count;
}

/**
 * Start `count` workers for a data-parallel fit, each holding the model, its
 * compiled objective and the training feed for the whole fit. `step(parts,
 * params)` sends part `s` (`{ rows, noise }`) to worker `s` with the current
 * parameters, and resolves with the `{ value, gradient }` of each part, in
 * the parts' order; `terminate()` stops them all.
 * @private
 */
export async function startShards(model, feed, constants, count, { setup = [], workerModule, createWorker }) {
  const modules = (Array.isArray(setup) ? setup : [setup]).map(String);
  const why = cannotCross(model, {}, modules.length > 0 || Boolean(createWorker));
  if (why) throw new Error(`fit: the batches cannot be sharded over workers: ${why}`);
  const how = { entry: String(workerModule ?? import.meta.url), chosen: workerModule !== undefined, createWorker };
  const json = model.toJSON();
  const pool = [];
  /** A worker that answers one request at a time. */
  const start = async (_, i) => {
    const w = { current: null, failure: null };
    const settle = (fn, v) => {
      const c = w.current;
      w.current = null;
      c?.[fn](v);
    };
    const handle = await spawn(how, (msg) => {
      if (msg.failed) return settle('reject', new Error(`fit: a setup module failed in a worker:\n${msg.failed}`));
      if (msg.shard === 'error') return settle('reject', new Error(`fit: a worker failed on its shard of the batch:\n${msg.error}`));
      settle('resolve', msg);
    }, (e) => {
      w.failure = new Error(`fit: a worker failed (${e.message})`);
      settle('reject', w.failure);
    }).catch((e) => {
      throw new Error(`fit: a worker failed to start (${e.message}). An application whose bundler does not build ` +
        'nn\'s worker can start its own with createWorker (see fitMany).');
    });
    w.terminate = handle.terminate;
    w.request = (msg) => new Promise((resolve, reject) => {
      if (w.failure) return reject(w.failure);
      w.current = { resolve, reject };
      handle.post(msg);
    });
    pool[i] = w;
    await w.request({ setup: modules });
    await w.request({ shard: 'start', model: json, feed, constants });
  };
  const terminate = () => {
    for (const w of pool) w?.terminate();
    pool.length = 0;
  };
  // Every start settled before any failure is reported, so that none is left running.
  const started = await Promise.allSettled(Array.from({ length: count }, start));
  const failed = started.find((r) => r.status === 'rejected');
  if (failed) {
    terminate();
    throw failed.reason;
  }
  return {
    count,
    step: (parts, params) => Promise.all(parts.map((p, s) => pool[s].request({ shard: 'step', params, rows: p.rows, noise: p.noise }))),
    terminate,
  };
}
