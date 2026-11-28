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

const STEPS = { adam: adamStep, sgd: gradientStep, momentum: momentumStep, rmsprop: rmspropStep };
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

/** The graph's inputs, `{ X, mask? }`, at rows `idx`. */
function gatherInputs(inputs, idx) {
  const out = { X: gather(inputs.X, idx) };
  if (inputs.mask) out.mask = gather(inputs.mask, idx);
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
  let step = run.next();
  while (!step.done) {
    await yieldToEventLoop();
    step = run.next();
  }
  return step.value;
}

/** Train without yielding: the same loop, the same history, blocking. */
export function fitSync(model, X, y, options = {}) {
  const run = epochs(model, X, y, options);
  let step = run.next();
  while (!step.done) step = run.next();
  return step.value;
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
 * @returns {Generator<void, { loss: number[], valLoss?: number[], epochs: number, stopped: string|null }>}
 */
export function* epochs(model, X, y, options = {}) {
  const {
    optimizer = 'adam', learningRate = 1e-3, epochs = 100, batchSize = 32, sampleWeight,
    validationSplit = 0, validationData, shuffle: doShuffle = true, clipNorm, metrics = {},
    callbacks = [], onEpochEnd, signal, precision = 1, verbose = false, optimizerOptions = {},
  } = options;
  const Xall = model.inputFeed(X, 'fit: X');
  const n = Xall.X.shape[0];
  const yRows = Array.isArray(y[0]) ? y : y.map((v) => [v]);
  if (yRows.length !== n) throw new Error(`fit: ${n} rows of X but ${yRows.length} of y`);
  if (sampleWeight && sampleWeight.length !== n) throw new Error('fit: sampleWeight needs one weight per row');
  const rng = model.rng;

  // Train / validation rows.
  let trainIdx = Array.from({ length: n }, (_, i) => i);
  let valIdx = [];
  if (validationSplit > 0) {
    shuffle(trainIdx, rng);
    const nv = Math.max(1, Math.round(validationSplit * n));
    valIdx = trainIdx.slice(0, nv);
    trainIdx = trainIdx.slice(nv);
  }
  const rowsOf = (idx) => idx.map((i) => yRows[i]);
  const weightsOf = (idx) => (sampleWeight ? idx.map((i) => sampleWeight[i]) : undefined);

  // Target statistics from the training rows that carry a target.
  if (model.options.normalizeY) {
    const m = yRows[0].length;
    const mean = new Array(m).fill(0), sd = new Array(m).fill(0);
    for (let j = 0; j < m; j++) {
      let s = 0, s2 = 0, cnt = 0;
      for (const i of trainIdx) {
        const w = sampleWeight ? sampleWeight[i] : 1;
        const v = yRows[i][j];
        if (!(w > 0) || typeof v !== 'number' || !Number.isFinite(v)) continue;
        s += v;
        s2 += v ** 2;
        cnt++;
      }
      if (cnt === 0) throw new Error('fit: total training sampleWeight must be > 0');
      mean[j] = s / cnt;
      sd[j] = Math.sqrt(Math.max(s2 / cnt - mean[j] ** 2, 0)) || 1;
    }
    model.yStats = { mean, sd };
  }

  const trainFeed = model.targetFeed(gatherInputs(Xall, trainIdx), rowsOf(trainIdx), weightsOf(trainIdx), 'fit');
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

  const history = { loss: [], epochs: 0, stopped: null };
  if (valFeed) history.valLoss = [];
  for (const k of Object.keys(metrics)) history[k] = [];
  const optOpts = { learningRate, ...optimizerOptions };
  let stopReason = null;
  const ctx = { model, optimizerOptions: optOpts, stop: (why = 'stopped by a callback') => { stopReason = why; } };

  const endOfEpoch = (epoch, loss) => {
    const logs = { loss };
    if (valFeed) logs.valLoss = model.compiled('eval').value(model.params, { ...valFeed, ...regFeed });
    if (valFeed && Object.keys(metrics).length) {
      const pred = model.predict(valRows());
      const yTrue = valTargets();
      for (const [k, fn] of Object.entries(metrics)) logs[k] = fn(yTrue, pred);
    }
    if (!Number.isFinite(loss) || (logs.valLoss !== undefined && !Number.isFinite(logs.valLoss))) throw nonFinite(loss, epoch);
    history.loss.push(loss);
    if (valFeed) history.valLoss.push(logs.valLoss);
    for (const k of Object.keys(metrics)) history[k].push(logs[k]);
    history.epochs = epoch + 1;
    for (const cb of callbacks) cb.onEpochEnd?.(epoch, logs, ctx);
    onEpochEnd?.(epoch, logs, ctx);
    if (verbose) console.log(`epoch ${epoch + 1}: loss ${loss.toFixed(4)}${logs.valLoss !== undefined ? `, val ${logs.valLoss.toFixed(4)}` : ''}`);
    if (signal?.aborted) stopReason = 'aborted';
    return stopReason;
  };
  // Validation rows as the caller gave them, for the metrics.
  const valRows = () => (validationData ? validationData[0] : valIdx.map((i) => X[i]));
  const valTargets = () => {
    const rows = validationData ? (Array.isArray(validationData[1][0]) ? validationData[1] : validationData[1].map((v) => [v])) : rowsOf(valIdx);
    return rows[0].length === 1 ? rows.map((r) => r[0]) : rows;
  };

  const step = model.compiled('train');

  if (optimizer === 'lbfgs') {
    if (model.isStochastic) {
      throw new Error('fit: L-BFGS needs a deterministic objective; this model has dropout. Use adam, or drop the dropout layers.');
    }
    const keys = Object.keys(model.params);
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
    let done = 0;
    let epoch = 0;
    while (done < epochs) {
      const chunk = Math.min(LBFGS_CHUNK, epochs - done);
      const res = lbfgs(f, x, { maxIter: chunk, tol: options.tol ?? 1e-6, ...optimizerOptions });
      x = res.x;
      write(x);
      done += Math.max(1, res.iterations);
      const why = endOfEpoch(epoch++, res.fx);
      yield;
      if (why || signal?.aborted) { stopReason = stopReason ?? 'aborted'; break; }
      if (res.converged) { stopReason = 'converged'; break; }
    }
    history.stopped = stopReason;
    for (const cb of callbacks) cb.onTrainEnd?.(ctx);
    return history;
  }

  const update = STEPS[optimizer];
  if (!update) throw new Error(`fit: unknown optimizer "${optimizer}"; one of ${Object.keys(STEPS).join(', ')}, lbfgs`);
  const state = {};
  const order = Array.from({ length: nTrain }, (_, i) => i);
  for (let epoch = 0; epoch < epochs; epoch++) {
    if (doShuffle) shuffle(order, rng);
    let lossSum = 0;
    let weightSum = 0;
    for (let start = 0; start < nTrain; start += batchSize) {
      const idx = order.slice(start, start + batchSize);
      const wBatch = gather(trainFeed.w, idx);
      let batchWeight = 0;
      for (let k = 0; k < wBatch.data.length; k++) batchWeight += wBatch.data[k];
      if (!(batchWeight > 0)) continue;
      const feed = {
        ...gatherInputs(trainFeed, idx),
        y: gather(trainFeed.y, idx),
        w: wBatch,
        ...drawStochastic(model, idx.length, rng, trainFeed.X.shape[1]),
        ...regFeed,
      };
      const { value, gradient } = step(model.params, feed);
      if (!Number.isFinite(value)) throw nonFinite(value, epoch);
      if (clipNorm) clip(gradient, clipNorm);
      for (const k of Object.keys(model.params)) state[k] = update(model.params[k].data, gradient[k].data, state[k] ?? null, optOpts);
      lossSum += value * batchWeight;
      weightSum += batchWeight;
    }
    const why = endOfEpoch(epoch, lossSum / weightSum);
    yield;
    if (why || signal?.aborted) { stopReason = stopReason ?? 'aborted'; break; }
  }
  history.stopped = stopReason;
  for (const cb of callbacks) cb.onTrainEnd?.(ctx);
  return history;
}
