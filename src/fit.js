/**
 * The training loop. See docs/DESIGN-0.1.md, section 5.6.
 *
 * `fit` is asynchronous: it yields to the event loop at the end of every
 * epoch, so a notebook page repaints, `onEpochEnd` can report, and an
 * `AbortSignal` stops it between two epochs with the model consistent.
 * `fitSync` runs the same loop without yielding, for a caller whose contract
 * is synchronous, an estimator in a ds Pipeline being the case. Both drive
 * one generator, `epochs()`, which pauses at the end of every epoch. The
 * update rules come from opt; the objective is the model's, compiled by grad
 * with the batch, the targets, the weights and the masks as inputs.
 */

import { adamStep, gradientStep, lbfgs, momentumStep, rmspropStep } from '@tangent.to/opt';
import { shardWorkers, startShards } from './parallel.js';

const STEPS = { adam: adamStep, sgd: gradientStep, momentum: momentumStep, rmsprop: rmspropStep };
const CHECKPOINT = 'nn-checkpoint/1';
const LBFGS_CHUNK = 10;

/**
 * Draw one batch's masks and noise for every stochastic layer, from the
 * model's `stochastic` map: `{ key: { kind: 'dropout' | 'uniform', p, shape } }`.
 * A shape's open sequence length (`null`) is the batch's, `steps`.
 */
export function drawStochastic(model, n, rng, steps = null) {
  const feed = {};
  for (const [key, spec] of Object.entries(model.stochastic)) {
    const dims = spec.shape.map((d) => d ?? steps);
    const data = new Float64Array(n * dims.reduce((a, b) => a * b, 1));
    if (spec.kind === 'dropout') {
      const keep = 1 / (1 - spec.p);
      for (let i = 0; i < data.length; i++) data[i] = rng.float() < spec.p ? 0 : keep;
    } else {
      // Uniform noise for a concrete mask, kept off 0 and 1 where its logit diverges.
      for (let i = 0; i < data.length; i++) data[i] = Math.min(1 - 1e-7, Math.max(1e-7, rng.float()));
    }
    feed[key] = { data, shape: [n, ...dims] };
  }
  return feed;
}

/** Rows `idx` (along the first axis) of a tensor of any rank, as a fresh tensor. */
function gather(t, idx) {
  const d = t.data.length / t.shape[0];
  const out = new Float64Array(idx.length * d);
  for (let k = 0; k < idx.length; k++) out.set(t.data.subarray(idx[k] * d, idx[k] * d + d), k * d);
  return { data: out, shape: [idx.length, ...t.shape.slice(1)] };
}

/** The keys of a feed that hold the batch's inputs, one row per example. */
const INPUT_KEYS = ['X', 'mask', 'nn/reverse'];

/** The graph's inputs, `{ X, mask?, … }`, at rows `idx`. */
function gatherInputs(inputs, idx) {
  const out = {};
  for (const k of INPUT_KEYS) if (inputs[k]) out[k] = gather(inputs[k], idx);
  return out;
}

/** The batch at rows `idx` of a training feed: its inputs, targets and weights. @private */
export function gatherBatch(feed, idx) {
  return { ...gatherInputs(feed, idx), y: gather(feed.y, idx), w: gather(feed.w, idx) };
}

/** Rows `a` to `e` of every tensor of a feed. */
function sliceRows(feed, a, e) {
  const out = {};
  for (const [k, t] of Object.entries(feed)) {
    const d = t.data.length / t.shape[0];
    out[k] = { data: t.data.slice(a * d, e * d), shape: [e - a, ...t.shape.slice(1)] };
  }
  return out;
}

function shuffle(idx, rng) {
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rng.float() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
}

/** Global gradient norm over every parameter tensor, and the scaling if it exceeds `max`. */
function clip(gradients, max) {
  let s = 0;
  for (const g of Object.values(gradients)) for (let i = 0; i < g.data.length; i++) s += g.data[i] * g.data[i];
  const norm = Math.sqrt(s);
  if (norm > max) {
    const f = max / norm;
    for (const g of Object.values(gradients)) for (let i = 0; i < g.data.length; i++) g.data[i] *= f;
  }
  return norm;
}

const yieldToEventLoop = () => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * Train, yielding to the event loop after every epoch.
 * @returns {Promise<Object>} the history
 */
export async function fit(model, X, y, options = {}) {
  const run = epochs(model, X, y, options);
  let pool = null;
  try {
    let step = run.next();
    while (!step.done) {
      const v = step.value;
      if (v?.relay) {
        // A worker's stand-in for a function of the calling thread: ask it.
        step = run.next(await options[RELAY_TO](v.relay));
        continue;
      }
      if (v?.shards) {
        // Data-parallel: start the workers once, then a batch's shards on each step.
        const { start, parts, params } = v.shards;
        if (start) pool = await startShards(model, start.feed, start.constants, start.count, options);
        step = run.next(start ? undefined : await pool.step(parts, params));
        continue;
      }
      await yieldToEventLoop();
      step = run.next();
    }
    return step.value;
  } finally {
    pool?.terminate();
  }
}

/** Train without yielding: the same loop, the same history, blocking. */
export function fitSync(model, X, y, options = {}) {
  if (shardWorkers(options) !== 1) throw new Error('fitSync: workers need fit, which waits for them; use fit, or leave workers out');
  const run = epochs(model, X, y, options);
  let step = run.next();
  while (!step.done) {
    if (step.value?.relay) throw new Error('fitSync: a callback of another thread needs fit');
    step = run.next();
  }
  return step.value;
}

/**
 * A function that lives in another thread: `fitMany` gives a worker's fit
 * objects marked with RELAY (their index, or 'onEpochEnd', 'metrics',
 * 'onCheckpoint') in place of the caller's callbacks, and a RELAY_TO
 * option that asks the calling thread to run them. @private
 */
export const RELAY = Symbol.for('@tangent.to/nn.relay');
export const RELAY_TO = Symbol.for('@tangent.to/nn.relayTo');

/** Whether a callback (or its stand-in) has a method. */
const hasMethod = (cb, m) => (cb[RELAY] !== undefined ? cb.methods.includes(m) : typeof cb[m] === 'function');

/** Plain JSON for optimizer and callback state: typed arrays tagged, infinities spelled out. */
export function toPlain(v) {
  if (v instanceof Float64Array) return { f64: Array.from(v) };
  if (typeof v === 'number' && !Number.isFinite(v)) return { num: String(v) };
  if (Array.isArray(v)) return v.map(toPlain);
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, toPlain(x)]));
  return v;
}

/** The inverse of {@link toPlain}. */
export function fromPlain(v) {
  if (Array.isArray(v)) return v.map(fromPlain);
  if (v && typeof v === 'object') {
    if (Array.isArray(v.f64) && Object.keys(v).length === 1) return Float64Array.from(v.f64);
    if (typeof v.num === 'string' && Object.keys(v).length === 1) return Number(v.num);
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, fromPlain(x)]));
  }
  return v;
}

/** FNV-1a over the bits of the training data, so a resume on other data is refused. */
function fingerprint(arrays) {
  let h = 0x811c9dc5;
  for (const a of arrays) {
    const words = new Uint32Array(a.buffer, a.byteOffset, a.length * 2);
    for (let i = 0; i < words.length; i++) h = Math.imul(h ^ words[i], 16777619) >>> 0;
    h = Math.imul(h ^ a.length, 16777619) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** Check a checkpoint against this run, and read it. */
function readCheckpoint(ckpt, model, run) {
  if (!ckpt || ckpt.format !== CHECKPOINT) throw new Error('fit: resume expects a checkpoint that fit passed to onCheckpoint');
  for (const key of ['optimizer', 'batchSize', 'shuffle']) {
    if (ckpt[key] !== run[key]) {
      throw new Error(`fit: the checkpoint was written with ${key} ${JSON.stringify(ckpt[key])}, this run has ${JSON.stringify(run[key])}; resume with the options it was written with`);
    }
  }
  if (ckpt.n !== run.n || ckpt.data !== run.data) {
    throw new Error('fit: the data differ from the checkpoint\'s (rows, values, targets or weights); resume on the data it was written on');
  }
  if (ckpt.callbacks.length !== run.callbacks.length) {
    throw new Error(`fit: the checkpoint has state for ${ckpt.callbacks.length} callbacks, this run has ${run.callbacks.length}; pass the same callbacks, freshly made`);
  }
  run.callbacks.forEach((cb, i) => {
    if (ckpt.callbacks[i] !== null && !hasMethod(cb, 'setState')) {
      throw new Error(`fit: callback ${i} has saved state but no setState; pass the same callbacks as when the checkpoint was written`);
    }
  });
  model.setParams(ckpt.model.params);
  model.yStats = ckpt.model.yStats ?? null;
  model.rng.setState(ckpt.rng);
  return ckpt;
}

function nonFinite(loss, epoch) {
  return new Error(
    `fit: the loss is ${loss} at epoch ${epoch}. Usual causes: a learning rate too high, ` +
      'targets on a large scale (normalizeY: true), inputs not standardized, or a recurrence that explodes (clipNorm).',
  );
}

/**
 * The training loop as a generator: one `yield` per epoch (per L-BFGS chunk).
 * `fit` and `fitSync` drive it.
 *
 * @param {import('./model.js').Model} model
 * @param {number[][]} X - rows
 * @param {number[]|number[][]} y - targets, a vector or rows
 * @param {Object} [options]
 * @param {'adam'|'sgd'|'momentum'|'rmsprop'|'lbfgs'} [options.optimizer='adam']
 * @param {number} [options.learningRate=1e-3]
 * @param {number} [options.epochs=100] - for L-BFGS, the maximum number of iterations
 * @param {number} [options.batchSize=32]
 * @param {number[]} [options.sampleWeight] - one weight per row; 0 where a target is missing
 * @param {number} [options.validationSplit=0] - fraction of rows held out, after a shuffle
 * @param {[number[][], number[]|number[][]]} [options.validationData]
 * @param {boolean} [options.shuffle=true]
 * @param {number} [options.clipNorm] - scale the gradient down to this global norm
 * @param {Object<string, (yTrue: number[], yPred: number[]) => number>} [options.metrics] - evaluated on the validation rows
 * @param {Object[]} [options.callbacks] - objects with `onEpochEnd(epoch, logs, ctx)` and optionally `onTrainEnd(ctx)`
 * @param {(epoch: number, logs: Object) => void} [options.onEpochEnd]
 * @param {AbortSignal} [options.signal]
 * @param {number} [options.precision=1] - τ in the concrete dropout regularizers
 * @param {boolean} [options.verbose=false]
 * @param {Object} [options.optimizerOptions] - passed to the update rule (beta1, momentum, decay, ...)
 * @param {(checkpoint: Object, epoch: number) => void} [options.onCheckpoint] - receives, at the end
 *   of an epoch, the training state as JSON data: the model, the optimizer's state, the random
 *   generator's position, the split, the shuffle order, the history and the callbacks' state
 * @param {number} [options.checkpointEvery=1] - epochs between checkpoints; the last epoch always has one
 * @param {Object} [options.resume] - a checkpoint to continue from, with the same data, optimizer,
 *   batch size and callbacks; `epochs` is the total, counted from the start of the first run
 * @param {number|'auto'} [options.workers=1] - data-parallel: each batch's gradient computed by this
 *   many workers on contiguous shards of its rows, summed here; the loop, the callbacks and the
 *   updates stay in this thread. Only `fit`, not `fitSync`, and not L-BFGS. 'auto' is the cores but one.
 * @param {string|URL|Array<string|URL>} [options.setup] - with workers: modules every worker imports (see fitMany)
 * @param {() => (Worker|Promise<Worker>)} [options.createWorker] - with workers: starts one worker (see fitMany)
 * @param {string|URL} [options.workerModule] - with workers: the module a worker imports (see fitMany)
 * @returns {Generator<void|{ relay: Object }, { loss: number[], valLoss?: number[], epochs: number, stopped: string|null }>}
 */
export function* epochs(model, X, y, options = {}) {
  const {
    optimizer = 'adam', learningRate = 1e-3, epochs = 100, batchSize = 32, sampleWeight,
    validationSplit = 0, validationData, shuffle: doShuffle = true, clipNorm, metrics = {},
    callbacks = [], onEpochEnd, signal, precision = 1, verbose = false, optimizerOptions = {},
    onCheckpoint, checkpointEvery = 1, resume,
  } = options;
  if (!(Number.isInteger(checkpointEvery) && checkpointEvery >= 1)) throw new Error('fit: checkpointEvery must be a positive integer');
  const workerCount = shardWorkers(options);
  if (workerCount !== 1 && optimizer === 'lbfgs') {
    throw new Error('fit: L-BFGS does not take workers: opt\'s L-BFGS calls the objective synchronously, within its line ' +
      'search, so its evaluations cannot wait for workers. Leave workers out, or train with adam.');
  }
  const Xall = model.inputFeed(X, 'fit: X');
  const n = Xall.X.shape[0];
  const yRows = Array.isArray(y[0]) ? y : y.map((v) => [v]);
  if (yRows.length !== n) throw new Error(`fit: ${n} rows of X but ${yRows.length} of y`);
  if (sampleWeight && sampleWeight.length !== n) throw new Error('fit: sampleWeight needs one weight per row');
  const rng = model.rng;
  const dataPrint = onCheckpoint || resume
    ? fingerprint([Xall.X.data, ...(Xall.mask ? [Xall.mask.data] : []), Float64Array.from(yRows.flat(Infinity), Number),
      ...(sampleWeight ? [Float64Array.from(sampleWeight, Number)] : [])])
    : null;
  const resumed = resume
    ? readCheckpoint(resume, model, { optimizer, batchSize, shuffle: doShuffle, n, data: dataPrint, callbacks })
    : null;

  // Train / validation rows.
  let trainIdx = Array.from({ length: n }, (_, i) => i);
  let valIdx = [];
  if (resumed) {
    trainIdx = resumed.split.train.slice();
    valIdx = resumed.split.val.slice();
  } else if (validationSplit > 0) {
    if (validationData) throw new Error('fit: validationSplit and validationData both given; give one');
    shuffle(trainIdx, rng);
    const nv = Math.max(1, Math.round(validationSplit * n));
    valIdx = trainIdx.slice(0, nv);
    trainIdx = trainIdx.slice(nv);
  }
  const rowsOf = (idx) => idx.map((i) => yRows[i]);
  const weightsOf = (idx) => (sampleWeight ? idx.map((i) => sampleWeight[i]) : undefined);

  // Target statistics from the training targets that carry weight: computed
  // on the targets as the loss sees them (per row, or per real step), then
  // applied in place, in the order the rows were summed before.
  const standardize = model.options.normalizeY && !resumed;
  if (standardize) model.yStats = null;
  const trainFeed = model.targetFeed(gatherInputs(Xall, trainIdx), rowsOf(trainIdx), weightsOf(trainIdx), 'fit');
  if (standardize) {
    const { data: yd } = trainFeed.y;
    const { data: wd } = trainFeed.w;
    const m = trainFeed.y.shape.at(-1);
    const rows = yd.length / m;
    const mean = new Array(m).fill(0), sd = new Array(m).fill(0);
    for (let j = 0; j < m; j++) {
      let s = 0, s2 = 0, cnt = 0;
      for (let r = 0; r < rows; r++) {
        if (!(wd[r * m + j] > 0)) continue;
        const v = yd[r * m + j];
        s += v;
        s2 += v ** 2;
        cnt++;
      }
      if (cnt === 0) throw new Error('fit: total training sampleWeight must be > 0');
      mean[j] = s / cnt;
      sd[j] = Math.sqrt(Math.max(s2 / cnt - mean[j] ** 2, 0)) || 1;
    }
    model.yStats = { mean, sd };
    for (let r = 0; r < rows; r++) {
      for (let j = 0; j < m; j++) if (wd[r * m + j] > 0) yd[r * m + j] = (yd[r * m + j] - mean[j]) / sd[j];
    }
  }
  let totalTrainWeight = 0;
  for (let i = 0; i < trainFeed.w.data.length; i++) totalTrainWeight += trainFeed.w.data[i];
  if (!(totalTrainWeight > 0)) throw new Error('fit: total training sampleWeight must be > 0');

  let valFeed = null;
  if (validationData) {
    const [Xv, yv, wv] = validationData;
    valFeed = model.targetFeed(model.inputFeed(Xv, 'fit: validation X'), yv, wv, 'fit');
  } else if (valIdx.length) {
    valFeed = model.targetFeed(gatherInputs(Xall, valIdx), rowsOf(valIdx), weightsOf(valIdx), 'fit');
    let valWeight = 0;
    for (let i = 0; i < valFeed.w.data.length; i++) valWeight += valFeed.w.data[i];
    if (!(valWeight > 0)) valFeed = null;
  }
  const nTrain = trainIdx.length;
  const regFeed = model.hasRegularizers ? { 'nn/invTauN': 1 / (precision * nTrain) } : {};

  const history = resumed ? fromPlain(resumed.history) : { loss: [], epochs: 0, stopped: null };
  // A worker's metrics are the calling thread's functions: their names come along.
  const metricNames = metrics[RELAY] !== undefined ? metrics.names : Object.keys(metrics);
  if (metricNames.length && !valFeed) {
    throw new Error('fit: metrics are computed on validation rows; give validationSplit or validationData (with rows of weight > 0)');
  }
  if (!resumed) {
    if (valFeed) history.valLoss = [];
    for (const k of metricNames) history[k] = [];
  }
  // A schedule may have changed the rate; the checkpoint's is the one in force.
  const optOpts = resumed ? fromPlain(resumed.optimizerOptions) : { learningRate, ...optimizerOptions };
  let stopReason = resumed ? resumed.stopped : null;
  // What the optimizer branch adds to a checkpoint: the order and the update
  // rule's state, or L-BFGS's iteration count.
  let branchState = () => ({});
  const ctx = { model, optimizerOptions: optOpts, stop: (why = 'stopped by a callback') => { stopReason = why; } };
  /**
   * Call `method` of a callback, or of its stand-in in a worker: then the
   * calling thread runs it on its copy of the model, and what it changed
   * (a stop, the optimizer's options, the parameters) comes back.
   */
  function* call(target, method, args, withCtx) {
    if (target[RELAY] === undefined) return target[method](...args, ...(withCtx ? [ctx] : []));
    const reply = yield {
      relay: { target: target[RELAY], method, args, optimizerOptions: { ...optOpts }, params: model.getParams(), yStats: model.yStats },
    };
    if (reply.stop) stopReason = reply.stop;
    Object.assign(optOpts, reply.optimizerOptions);
    model.setParams(reply.params);
    return reply.value;
  }
  function* callbackStates() {
    const out = [];
    for (const cb of callbacks) out.push(hasMethod(cb, 'getState') ? toPlain(yield* call(cb, 'getState', [], false)) : null);
    return out;
  }
  const checkpoint = (nextEpoch, callbackState) => ({
    format: CHECKPOINT,
    epoch: nextEpoch,
    optimizer,
    batchSize,
    shuffle: doShuffle,
    n,
    data: dataPrint,
    model: model.toJSON(),
    rng: rng.getState(),
    split: { train: trainIdx.slice(), val: valIdx.slice() },
    optimizerOptions: toPlain(optOpts),
    history: toPlain(history),
    callbacks: callbackState,
    // An abort is the reason to resume, not a reason to stay stopped.
    stopped: stopReason === 'aborted' ? null : stopReason,
    ...branchState(),
  });
  if (resumed) {
    for (let i = 0; i < callbacks.length; i++) {
      if (resumed.callbacks[i] !== null) yield* call(callbacks[i], 'setState', [fromPlain(resumed.callbacks[i])], false);
    }
  }

  function* endOfEpoch(epoch, loss, last) {
    const logs = { loss };
    if (valFeed) logs.valLoss = model.compiled('eval').value(model.params, { ...valFeed, ...regFeed });
    if (valFeed && metricNames.length) {
      const pred = model.predict(valRows());
      const yTrue = valTargets();
      if (metrics[RELAY] !== undefined) Object.assign(logs, yield* call(metrics, 'compute', [yTrue, pred], false));
      else for (const [k, fn] of Object.entries(metrics)) logs[k] = fn(yTrue, pred);
    }
    if (!Number.isFinite(loss) || (logs.valLoss !== undefined && !Number.isFinite(logs.valLoss))) throw nonFinite(loss, epoch);
    history.loss.push(loss);
    if (valFeed) history.valLoss.push(logs.valLoss);
    for (const k of metricNames) history[k].push(logs[k]);
    history.epochs = epoch + 1;
    for (const cb of callbacks) if (hasMethod(cb, 'onEpochEnd')) yield* call(cb, 'onEpochEnd', [epoch, logs], true);
    if (onEpochEnd) yield* call(onEpochEnd[RELAY] !== undefined ? onEpochEnd : { onEpochEnd }, 'onEpochEnd', [epoch, logs], true);
    if (verbose) console.log(`epoch ${epoch + 1}: loss ${loss.toFixed(4)}${logs.valLoss !== undefined ? `, val ${logs.valLoss.toFixed(4)}` : ''}`);
    if (signal?.aborted) stopReason = 'aborted';
    // After every callback, so their state and a schedule's rate are this epoch's.
    if (onCheckpoint && ((epoch + 1) % checkpointEvery === 0 || last || stopReason)) {
      const ckpt = checkpoint(epoch + 1, yield* callbackStates());
      yield* call(onCheckpoint[RELAY] !== undefined ? onCheckpoint : { onCheckpoint }, 'onCheckpoint', [ckpt, epoch], false);
    }
    return stopReason;
  }
  function* finish() {
    history.stopped = stopReason;
    for (const cb of callbacks) if (hasMethod(cb, 'onTrainEnd')) yield* call(cb, 'onTrainEnd', [], true);
    return history;
  }
  // A checkpoint written as the run stopped (early stopping, convergence) ends here too.
  if (stopReason) return yield* finish();
  // Validation rows as the caller gave them, for the metrics.
  const valRows = () => (validationData ? validationData[0] : valIdx.map((i) => X[i]));
  const valTargets = () => {
    // Targets per step go to the metrics as they were given.
    if (model.sequenceOutput) return validationData ? validationData[1] : rowsOf(valIdx);
    const rows = validationData ? (Array.isArray(validationData[1][0]) ? validationData[1] : validationData[1].map((v) => [v])) : rowsOf(valIdx);
    return rows[0].length === 1 ? rows.map((r) => r[0]) : rows;
  };

  const step = model.compiled('train');
  // Fixed parameters (fourierFeatures' B) are saved, not trained.
  const trained = Object.keys(model.params).filter((k) => !model.fixed.has(k));

  if (optimizer === 'lbfgs') {
    if (model.isStochastic) {
      throw new Error('fit: L-BFGS needs a deterministic objective; this model has dropout. Use adam, or drop the dropout layers.');
    }
    const keys = trained;
    const sizes = keys.map((k) => model.params[k].data.length);
    const total = sizes.reduce((a, b) => a + b, 0);
    const flatten = (map) => {
      const v = new Array(total);
      let o = 0;
      for (const k of keys) { for (const x of map[k].data) v[o++] = x; }
      return v;
    };
    const write = (v) => {
      let o = 0;
      for (const k of keys) { model.params[k].data.set(v.slice(o, o + model.params[k].data.length)); o += model.params[k].data.length; }
    };
    const feed = { ...trainFeed, ...regFeed };
    const f = (v) => {
      write(v);
      const r = step(model.params, feed);
      return { value: r.value, gradient: flatten(r.gradient) };
    };
    let x = flatten(model.params);
    // L-BFGS restarts its memory every chunk, so a chunk boundary is a
    // clean place to stop and resume: the iterate and the count are the state.
    let done = resumed ? resumed.lbfgsDone : 0;
    let epoch = resumed ? resumed.epoch : 0;
    let converged = false;
    branchState = () => ({ lbfgsDone: done, ...(converged ? { stopped: 'converged' } : {}) });
    while (done < epochs) {
      const chunk = Math.min(LBFGS_CHUNK, epochs - done);
      const res = lbfgs(f, x, { maxIter: chunk, tol: options.tol ?? 1e-6, ...optimizerOptions });
      x = res.x;
      write(x);
      done += Math.max(1, res.iterations);
      converged = res.converged;
      const why = yield* endOfEpoch(epoch++, res.fx, done >= epochs || converged);
      yield;
      if (why || signal?.aborted) { stopReason = stopReason ?? 'aborted'; break; }
      if (converged) { stopReason = 'converged'; break; }
    }
    return yield* finish();
  }

  const update = STEPS[optimizer];
  if (!update) throw new Error(`fit: unknown optimizer "${optimizer}"; one of ${Object.keys(STEPS).join(', ')}, lbfgs`);
  const state = resumed ? fromPlain(resumed.optimizerState) : {};
  const order = resumed ? resumed.order.slice() : Array.from({ length: nTrain }, (_, i) => i);
  branchState = () => ({ order: order.slice(), optimizerState: toPlain(state) });
  // Data-parallel: no more shards than a batch has rows; fewer than two is the loop above.
  const shards = workerCount > 1 ? Math.min(workerCount, batchSize, nTrain) : 0;
  if (workerCount !== 1) history.workers = shards > 1 ? shards : 0;
  if (shards > 1) yield { shards: { start: { feed: trainFeed, constants: regFeed, count: shards } } };
  /**
   * A batch's objective and gradient from the workers. Shard `s`, contiguous
   * rows of the batch, has its own weighted mean `L_s = Σ_s l w / W_s`; the
   * batch's is `Σ_s W_s L_s / W` with `W = Σ_s W_s`, and so is its gradient,
   * summed here in the shards' order. The masks and noise are drawn here for
   * the whole batch, as in one thread, and each shard gets its rows of them.
   */
  function* sharded(idx, wBatch) {
    const b = idx.length;
    const noise = drawStochastic(model, b, rng, trainFeed.X.shape[1]);
    const per = wBatch.data.length / b;
    const parts = [];
    for (let s = 0; s < shards; s++) {
      const a = Math.floor((s * b) / shards);
      const e = Math.floor(((s + 1) * b) / shards);
      let weight = 0;
      for (let k = a * per; k < e * per; k++) weight += wBatch.data[k];
      // A shard without weight adds nothing to the batch's loss (its own mean is 0/0).
      if (weight > 0) parts.push({ rows: Int32Array.from(idx.slice(a, e)), noise: sliceRows(noise, a, e), weight });
    }
    const params = {};
    for (const k of Object.keys(model.params)) params[k] = model.params[k].data;
    const results = yield { shards: { parts, params } };
    let total = 0;
    for (const p of parts) total += p.weight;
    let value = 0;
    const gradient = {};
    for (const k of trained) gradient[k] = { data: new Float64Array(model.params[k].data.length), shape: model.params[k].shape.slice() };
    results.forEach((r, s) => {
      const c = parts[s].weight;
      value += c * r.value;
      for (const k of trained) {
        const g = gradient[k].data;
        const gs = r.gradient[k];
        for (let i = 0; i < g.length; i++) g[i] += c * gs[i];
      }
    });
    for (const k of trained) {
      const g = gradient[k].data;
      for (let i = 0; i < g.length; i++) g[i] /= total;
    }
    return { value: value / total, gradient };
  }
  for (let epoch = resumed ? resumed.epoch : 0; epoch < epochs; epoch++) {
    if (doShuffle) shuffle(order, rng);
    let lossSum = 0;
    let weightSum = 0;
    for (let start = 0; start < nTrain; start += batchSize) {
      const idx = order.slice(start, start + batchSize);
      const wBatch = gather(trainFeed.w, idx);
      let batchWeight = 0;
      for (let k = 0; k < wBatch.data.length; k++) batchWeight += wBatch.data[k];
      if (!(batchWeight > 0)) continue;
      let value, gradient;
      if (shards > 1) {
        ({ value, gradient } = yield* sharded(idx, wBatch));
      } else {
        const feed = {
          ...gatherInputs(trainFeed, idx),
          y: gather(trainFeed.y, idx),
          w: wBatch,
          ...drawStochastic(model, idx.length, rng, trainFeed.X.shape[1]),
          ...regFeed,
        };
        ({ value, gradient } = step(model.params, feed));
      }
      if (!Number.isFinite(value)) throw nonFinite(value, epoch);
      for (const k of model.fixed) delete gradient[k];
      if (clipNorm) clip(gradient, clipNorm);
      for (const k of trained) state[k] = update(model.params[k].data, gradient[k].data, state[k] ?? null, optOpts);
      lossSum += value * batchWeight;
      weightSum += batchWeight;
    }
    const why = yield* endOfEpoch(epoch, lossSum / weightSum, epoch === epochs - 1);
    yield;
    if (why || signal?.aborted) { stopReason = stopReason ?? 'aborted'; break; }
  }
  return yield* finish();
}
