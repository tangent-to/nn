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
 * What cannot cross: functions. A model with a registered custom layer, a
 * lambda layer or a custom loss, and `fit` options holding callbacks,
 * `onEpochEnd`, metrics or a signal, are fitted in this thread instead, or
 * refused when `workers` is asked for explicitly (see `fitMany`).
 */

import { BUILT_IN_LAYERS, fromJSON } from './serialize.js';

const isDeno = typeof globalThis.Deno !== 'undefined';
const isNode = !isDeno && typeof globalThis.process !== 'undefined' && globalThis.process.versions?.node != null;
// Set in fitMany's own workers. A worker imports nn's URL; when a bundler has
// inlined nn into an application's chunk, that runs the application too, and
// a fitMany at its top level must not start workers of its own from there.
const IN_FIT_WORKER = Symbol.for('@tangent.to/nn.fitWorker');
// A specifier in a variable, so bundlers for the browser leave it alone.
const WORKER_THREADS = 'node:worker_threads';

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
 * Start a worker that imports `entry` and calls its `serveWorker`. Returns
 * `{ post, terminate }` and calls `onMessage(data)` / `onError(error)`.
 */
async function spawn(entry, onMessage, onError) {
  const source = `globalThis[Symbol.for('@tangent.to/nn.fitWorker')] = true; import(${JSON.stringify(entry)}).then((m) => { if (typeof m.serveWorker !== 'function') throw new Error(${JSON.stringify(`${entry} does not export serveWorker`)}); return m.serveWorker(); })`;
  if (isNode) {
    const { Worker } = await import(WORKER_THREADS);
    // An eval worker is a script; its dynamic import loads nn as a module.
    const w = new Worker(source, { eval: true });
    w.on('message', onMessage);
    w.on('error', onError);
    w.on('exit', (code) => { if (code !== 0) onError(new Error(`a worker exited with code ${code}`)); });
    return { post: (m) => w.postMessage(m), terminate: () => w.terminate() };
  }
  const url = URL.createObjectURL(new Blob([`${source};`], { type: 'text/javascript' }));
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

/** One fit, in whatever thread runs it: the JSON in, the fitted state out. */
async function fitJob({ model: json, rng, X, y, options }) {
  const model = fromJSON(json);
  // fromJSON leaves the generator where building the model leaves it; the
  // model may have drawn since (an earlier fit, Monte Carlo predictions).
  model.rng.setState(rng);
  const history = await model.fit(X, y, options);
  return { params: model.toJSON().params, yStats: model.yStats, rng: model.rng.getState(), history };
}

/**
 * The worker's side: answer `{ id, job }` messages with `{ id, result }` or
 * `{ id, error }`. Exported for the worker, which imports nn and calls it;
 * not for use otherwise.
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
  listen(async ({ id, job }) => {
    try {
      post({ id, result: await fitJob(job) });
    } catch (e) {
      post({ id, error: e?.stack || String(e) });
    }
  });
  post({ ready: true });
}

/** Why a job cannot go to a worker, or null. */
function cannotCross(model, options) {
  const json = model.toJSON();
  if (json.options.loss === null) return 'the model has a custom loss';
  const types = [];
  const walk = (l) => {
    types.push(l.type);
    if (l.inner) walk(l.inner);
  };
  json.layers.forEach(walk);
  if (types.includes('lambda')) return 'the model has a lambda layer';
  const custom = types.find((t) => !BUILT_IN_LAYERS.has(t));
  if (custom) return `the model has a custom layer ("${custom}")`;
  const fn = functionIn(options);
  if (fn) return `the fit options hold a function or an object a worker cannot receive (${fn})`;
  return null;
}

/** The path to the first value structured cloning would refuse or change, or null. */
function functionIn(v, path = 'options') {
  if (v === null || typeof v !== 'object') return typeof v === 'function' ? path : null;
  if (ArrayBuffer.isView(v)) return null;
  const proto = Object.getPrototypeOf(v);
  if (!Array.isArray(v) && proto !== Object.prototype && proto !== null) return path;
  for (const [k, x] of Object.entries(v)) {
    const found = functionIn(x, `${path}.${k}`);
    if (found) return found;
  }
  return null;
}

/** Write a worker's result into the model it was fitted for. */
function apply(model, { params, yStats, rng }) {
  model.setParams(params);
  model.yStats = yStats;
  model.rng.setState(rng);
}

/**
 * Fit several models, each on its own data: `model.fit(X, y, options)` for
 * every job, in workers when there are more than one and the environment
 * has them. Each model is fitted in place, exactly as `model.fit` would fit
 * it, and the histories come back in the jobs' order.
 *
 * @param {{ model: import('./model.js').Model, X: Array, y: Array, options?: Object }[]} jobs
 * @param {Object} [config]
 * @param {number|'auto'} [config.workers=1] - how many workers; 'auto' is the cores but one.
 *   With 1, or where no worker can start (an environment without them), the
 *   fits run here, one after another. A job a worker cannot take (a custom
 *   layer or loss, a function in its options) is refused when a number above
 *   1 was asked for, and runs here with 'auto'.
 * @param {string|URL} [config.workerModule] - the module a worker imports, which must export
 *   `serveWorker`; nn's own URL by default
 * @returns {Promise<Object[]>} the histories, in the jobs' order; the array's
 *   `workers` property is the number of workers that ran (0 when every fit
 *   ran in this thread)
 */
export async function fitMany(jobs, { workers = 1, workerModule } = {}) {
  if (!Array.isArray(jobs)) throw new Error('fitMany: jobs must be an array of { model, X, y, options }');
  jobs.forEach((j, i) => {
    if (!j || typeof j.model?.fit !== 'function') throw new Error(`fitMany: job ${i} needs a model`);
  });
  const auto = workers === 'auto';
  if (!auto && !(Number.isInteger(workers) && workers >= 1)) throw new Error(`fitMany: workers must be a positive integer or 'auto', got ${workers}`);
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
    const why = cannotCross(j.model, j.options ?? {});
    if (why && !auto) throw new Error(`fitMany: job ${i} cannot run in a worker: ${why}. Use workers: 1 (or 'auto', which fits such jobs here).`);
    (why ? local : remote).push(i);
  });
  const histories = new Array(jobs.length);
  const entry = String(workerModule ?? import.meta.url);
  const size = Math.min(count, remote.length);
  await Promise.all([
    runPool(entry, size, remote, jobs, histories),
    (async () => { for (const i of local) histories[i] = await here(jobs[i]); })(),
  ]);
  return Object.assign(histories, { workers: size });
}

/** Run the jobs `indices` on `size` workers, each taking the next job when it is free. */
async function runPool(entry, size, indices, jobs, histories) {
  if (indices.length === 0) return;
  const queue = indices.slice();
  const pool = [];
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
        w.current = i;
        w.post({ id: i, job: { model: model.toJSON(), rng: model.rng.getState(), X, y, options } });
      };
      const start = async () => {
        const w = {};
        const handle = await spawn(entry, (msg) => {
          if (msg.ready) return next(w);
          if (msg.error) return fail(new Error(`fitMany: job ${msg.id} failed in a worker:\n${msg.error}`));
          apply(jobs[msg.id].model, msg.result);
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
  }
}
