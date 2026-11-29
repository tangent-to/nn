/**
 * A model: a traced graph, the parameters it owns, and the compiled
 * objectives it evaluates through. See docs/DESIGN-0.1.md, sections 5.2 to
 * 5.9.
 */

import { add, compile, jacobian, reshape, variable } from '@tangent.to/grad';
import { createRng } from '@tangent.to/proba';
import { Layer, Tensor, shapeText } from './graph.js';
import { fit as runFit, fitSync as runFitSync, drawStochastic } from './fit.js';
import { NN1_LOSSES, lossByName, mse, savedLossArgs } from './losses.js';
import { LAMBDA_NAMES } from './layers/structural.js';

/** Rows as a tensor `{ data, shape: [n, d] }`, checking rectangularity. */
export function rowsTensor(X, d, what) {
  if (!Array.isArray(X) || X.length === 0) throw new Error(`${what}: expected a non-empty array of rows`);
  const n = X.length;
  const width = Array.isArray(X[0]) || X[0] instanceof Float64Array ? X[0].length : 1;
  if (d !== undefined && width !== d) throw new Error(`${what}: expected ${d} features per row, got ${width}`);
  const data = new Float64Array(n * width);
  for (let i = 0; i < n; i++) {
    const r = X[i];
    if (width === 1 && typeof r === 'number') {
      data[i] = r;
      continue;
    }
    if (r.length !== width) throw new Error(`${what}: row ${i} has ${r.length} values, expected ${width}`);
    for (let j = 0; j < width; j++) data[i * width + j] = r[j];
  }
  return { data, shape: [n, width] };
}

/**
 * Sequences as a padded batch: `X` is an array of sequences, each an array of
 * steps, each step `F` values (or one number when `F` is 1). Shorter
 * sequences are padded at the end with zeros up to `T`, or to the longest
 * when `T` is null, and `mask` (`[n, T]`, 1 for a real step) says which steps
 * are real. The mask is left out when every sequence fills the batch.
 * @returns {{ X: { data: Float64Array, shape: number[] }, mask?: { data: Float64Array, shape: number[] } }}
 */
export function sequenceTensor(X, [T, F], what) {
  if (!Array.isArray(X) || X.length === 0) throw new Error(`${what}: expected a non-empty array of sequences`);
  const n = X.length;
  let longest = 0;
  for (let i = 0; i < n; i++) {
    const seq = X[i];
    if (!Array.isArray(seq) || seq.length === 0) {
      throw new Error(`${what}: sequence ${i} must be a non-empty array of steps, each of ${F} value${F === 1 ? '' : 's'}`);
    }
    if (T !== null && seq.length > T) throw new Error(`${what}: sequence ${i} has ${seq.length} steps; the model takes at most ${T}`);
    longest = Math.max(longest, seq.length);
  }
  const steps = T ?? longest;
  const data = new Float64Array(n * steps * F);
  const mask = new Float64Array(n * steps);
  let ragged = false;
  for (let i = 0; i < n; i++) {
    const seq = X[i];
    if (seq.length < steps) ragged = true;
    for (let t = 0; t < seq.length; t++) {
      const step = seq[t];
      const at = (i * steps + t) * F;
      if (F === 1 && typeof step === 'number') {
        data[at] = step;
      } else if ((Array.isArray(step) || step instanceof Float64Array) && step.length === F) {
        for (let j = 0; j < F; j++) data[at + j] = step[j];
      } else {
        const got = Array.isArray(step) || step instanceof Float64Array ? `${step.length} values` : typeof step;
        throw new Error(`${what}: sequence ${i}, step ${t} has ${got}, expected ${F} value${F === 1 ? '' : 's'}`);
      }
      mask[i * steps + t] = 1;
    }
  }
  const feed = { X: { data, shape: [n, steps, F] } };
  if (ragged) feed.mask = { data: mask, shape: [n, steps] };
  return feed;
}

function resolveLoss(loss) {
  if (typeof loss === 'function') {
    if (loss.head && loss.outputs) return loss;
    // A custom loss reads every output column as a prediction of its target
    // unless it says otherwise, like mse.
    return Object.assign((...a) => loss(...a), { lossName: loss.lossName, lossArgs: loss.lossArgs, head: loss.head ?? 'mean', outputs: loss.outputs ?? ((m) => m) });
  }
  if (typeof loss === 'string') return lossByName(loss);
  throw new Error('loss: expected a function or the name of a built-in loss');
}

/** Layer types nn 0.1 rebuilds; a model with any other is written as nn/2. */
const NN1_TYPES = new Set(['dense', 'concat', 'slice', 'add', 'lambda', 'dropout', 'concreteDropout']);

/** Rows per prediction chunk: 128, or fewer so a chunk holds at most 4096 steps. */
const CHUNK_ROWS = 128;
const CHUNK_STEPS = 4096;
function chunkRows(inputs) {
  const steps = inputs.X.shape.length > 2 ? inputs.X.shape[1] : 1;
  return Math.max(1, Math.min(CHUNK_ROWS, Math.floor(CHUNK_STEPS / steps)));
}

/**
 * A neural network, with the methods to train and use it: `fit`, `fitSync`,
 * `predict`, `evaluate`, `predictGradient`, `summary`, `clone`, `toJSON`.
 * It holds the graph from an input tensor to an output tensor, the parameters
 * and the loss; `nn.model` and `nn.sequential` make one.
 */
export class Model {
  /**
   * @param {Tensor} input - the root tensor, from `nn.input`
   * @param {Tensor} output - the tensor to predict
   * @param {Object} [options]
   * @param {Function|string} [options.loss='mse'] - a built-in loss by name
   *   (`'mse'`, `'mae'`, `'huber'`, `'gaussianNLL'`, `'studentTNLL'`,
   *   `'poissonNLL'`, `'binaryCrossEntropy'`, `'crossEntropy'`), one from
   *   `nn.losses` (`nn.losses.huber(0.5)`), a registered name, or a function
   *   `(yPred, yTrue, w) => Var`
   * @param {boolean} [options.normalizeY=false] - standardize the targets in
   *   `fit` and undo it in `predict`; the noise column of a Gaussian head is
   *   shifted back too
   * @param {number} [options.seed] - for initialization, shuffles, masks and
   *   noise; drawn from the clock when absent, and reported by `summary`
   * @param {string} [options.name='model']
   */
  constructor(input, output, options = {}) {
    if (!(input instanceof Tensor) || input.layer !== null) throw new Error('model: input must be the tensor nn.input() returned');
    if (!(output instanceof Tensor)) throw new Error('model: output must be a tensor');
    // One vector per row, or one per step of the input's sequence (targets per step).
    const perStep = output.shape.length === 2 && input.shape.length === 2 && output.shape[0] === input.shape[0];
    if (output.shape.length !== 1 && !perStep) {
      throw new Error(`model: the output must be a vector per row, or per step of the input sequence; got ${shapeText(output.shape)} from an input of ${shapeText(input.shape)}`);
    }
    this.options = { loss: 'mse', normalizeY: false, name: 'model', ...options };
    this.name = this.options.name;
    this.loss = resolveLoss(this.options.loss ?? mse);
    if (this.options.normalizeY && !['mean', 'gaussian'].includes(this.loss.head)) {
      throw new Error(`normalizeY applies to a mean or a Gaussian head, not to ${this.loss.head}`);
    }
    if (this.loss.head === 'softmax') {
      if (output.shape.at(-1) < 2) throw new Error(`model: the ${this.loss.lossName} loss needs one output column per class, at least 2; the model has ${output.shape.at(-1)}`);
      if (output.layer?.type === 'dense' && output.layer.config.activation === 'softmax') {
        throw new Error(`model: the ${this.loss.lossName} loss takes logits; leave the softmax activation off the last layer, predict returns the probabilities`);
      }
    }
    this.input = input;
    this.output = output;
    /** @private */
    this.rng = createRng(this.options.seed);
    /** The seed the model was made with. @type {number} */
    this.seed = this.rng.seed;

    // Trace: tensors in topological order, layers in first-use order.
    /** @private */
    this.tensors = topo(output);
    for (const t of this.tensors) {
      if (t.layer === null && t !== input) {
        throw new Error('model: the graph reaches an input that is not the model\'s input; one input per model in this version');
      }
    }
    if (!this.tensors.includes(input)) throw new Error('model: the output does not depend on the input');
    // Layers in the order the user created their first tensor, so names and
    // the summary read top to bottom as the code was written, not as the
    // traversal happened to visit the branches.
    /** The layers, in the order they were first applied; each has its `name`. @type {Layer[]} */
    this.layers = [];
    for (const t of [...this.tensors].sort((a, b) => a.id - b.id)) if (t.layer && !this.layers.includes(t.layer)) this.layers.push(t.layer);

    // Names: given, or `<type>_<k>` in graph order.
    const counts = {};
    const taken = new Set(this.layers.map((l) => l.config.name).filter(Boolean));
    for (const layer of this.layers) {
      if (layer.config.name) {
        layer.name = layer.config.name;
        continue;
      }
      let k = (counts[layer.type] ?? 0) + 1;
      while (taken.has(`${layer.type}_${k}`)) k++;
      counts[layer.type] = k;
      layer.name = `${layer.type}_${k}`;
      taken.add(layer.name);
    }
    if (new Set(this.layers.map((l) => l.name)).size !== this.layers.length) throw new Error('model: two layers share a name');

    // Parameters, one build per layer, at the shapes of its first application.
    /**
     * The parameters, `{ 'dense_1/W': { data: Float64Array, shape }, … }`, keyed `layer/name`.
     * @type {Object<string, { data: Float64Array, shape: number[] }>}
     */
    this.params = {};
    /** Parameters saved with the model but not trained (a layer built them with `trainable: false`). @type {Set<string>} */
    this.fixed = new Set();
    /** @private */
    this.layerInputShapes = new Map();
    for (const t of [...this.tensors].sort((a, b) => a.id - b.id)) {
      if (!t.layer) continue;
      const shapes = t.inputs.map((i) => i.shape);
      const seen = this.layerInputShapes.get(t.layer);
      if (seen) {
        if (JSON.stringify(seen) !== JSON.stringify(shapes)) throw new Error(`${t.layer.name}: applied to inputs of different shapes; a shared layer keeps one set of weights`);
        continue;
      }
      this.layerInputShapes.set(t.layer, shapes);
      const built = t.layer.build(shapes, this.rng);
      if (!built) continue;
      for (const [k, v] of Object.entries(built)) {
        this.params[`${t.layer.name}/${k}`] = v;
        if (v.trainable === false) this.fixed.add(`${t.layer.name}/${k}`);
        delete v.trainable;
      }
    }
    /** Feed keys the loop draws per batch: `{ key: { kind, p, shape } }`. @private */
    this.stochastic = {};
    for (const layer of this.layers) {
      const spec = layer.stochastic(this.layerInputShapes.get(layer), layer.name);
      if (spec) Object.assign(this.stochastic, spec);
    }
    /** @private */
    this.hasRegularizers = this.layers.some((l) => l.regularizer !== Layer.prototype.regularizer);
    /** A bidirectional layer reverses each sequence within its length, from an index the batch carries. @private */
    this.needsReverse = this.layers.some((l) => l.type === 'bidirectional');
    /**
     * The targets' `{ mean, sd }` per column, set by `fit` with `normalizeY`; null otherwise.
     * @type {{ mean: number[], sd: number[] }|null}
     */
    this.yStats = null;
    this._compiled = {};
  }

  /** The input's feature shape: `[d]`, or `[steps, features]` (`steps` null when open). */
  get inputShape() {
    return this.input.shape;
  }
  /** The output's feature shape: `[k]`, or `[steps, k]` for a prediction per step. */
  get outputShape() {
    return this.output.shape;
  }
  /** The batch as the graph's inputs: `{ X }`, plus `mask` for sequences of unequal length. @private */
  inputFeed(X, what) {
    const shape = this.inputShape;
    if (shape.length === 1) return { X: rowsTensor(X, shape[0], what) };
    const feed = sequenceTensor(X, shape, what);
    if (this.needsReverse) feed['nn/reverse'] = reverseIndex(feed, this.sequenceLengths(feed));
    return feed;
  }

  /** True when the model predicts at every step of its input sequence. */
  get sequenceOutput() {
    return this.output.shape.length === 2;
  }
  /** Output columns: per row, or per step. */
  get outputWidth() {
    return this.output.shape.at(-1);
  }
  /** Each row's number of real steps: from the mask, or the batch's length. @private */
  sequenceLengths(inputs) {
    const [n, T] = inputs.X.shape;
    if (!inputs.mask) return new Array(n).fill(T);
    const m = inputs.mask.data;
    return Array.from({ length: n }, (_, i) => {
      let L = 0;
      for (let t = 0; t < T; t++) L += m[i * T + t];
      return L;
    });
  }

  /** The number of parameters, fixed ones included. @returns {number} */
  get nParams() {
    return Object.values(this.params).reduce((a, t) => a + t.data.length, 0);
  }
  /** Whether the model has dropout, so its training objective is random. */
  get isStochastic() {
    return Object.keys(this.stochastic).length > 0;
  }

  /** This layer's parameters out of the flat map, keyed by their own names. @private */
  layerParams(map, layer) {
    const out = {};
    const prefix = `${layer.name}/`;
    for (const k of Object.keys(map)) if (k.startsWith(prefix)) out[k.slice(prefix.length)] = map[k];
    return out;
  }

  /**
   * The graph on Vars. `feed.X` is the batch; masks and noise are under the
   * keys `stochastic` lists.
   * @private
   */
  forward(paramVars, feedVars, training) {
    const values = new Map([[this.input.id, feedVars.X]]);
    const n = feedVars.X.shape[0];
    for (const t of this.tensors) {
      if (!t.layer) continue;
      const ctx = { training, feed: feedVars, name: t.layer.name, n, mask: feedVars.mask ?? null };
      const v = t.layer.compute(this.layerParams(paramVars, t.layer), t.inputs.map((i) => values.get(i.id)), ctx);
      checkComputed(t, v, n);
      values.set(t.id, v);
    }
    return values.get(this.output.id);
  }

  /** The training objective: loss plus regularizers, dropout on. @private */
  objective(paramVars, feedVars) {
    let L = this.loss(this.forward(paramVars, feedVars, true), feedVars.y, feedVars.w);
    for (const layer of this.layers) {
      const r = layer.regularizer(this.layerParams(paramVars, layer), feedVars, layer.name);
      if (r) L = add(L, r);
    }
    return L;
  }

  /** Compiled objectives, built once each. @private */
  compiled(which) {
    if (!this._compiled[which]) {
      const fns = {
        train: (p, f) => this.objective(p, f),
        eval: (p, f) => this.loss(this.forward(p, f, false), f.y, f.w),
        forward: (p, f) => this.forward(p, f, false),
        forwardMC: (p, f) => this.forward(p, f, true),
      };
      this._compiled[which] = compile(fns[which]);
    }
    return this._compiled[which];
  }

  /**
   * Train the model in place, and resolve with the history. Asynchronous: it
   * yields to the event loop after every epoch, so a page repaints and
   * `signal` can stop it between two epochs.
   *
   * @param {number[]|number[][]|number[][][]} X - rows of features, or for a sequence input
   *   sequences, each an array of steps of features
   * @param {number[]|number[][]|number[][][]} y - one target per row (a number, or a row
   *   of numbers); class labels `0 … K−1` or rows of `K` probabilities for
   *   `crossEntropy`; for a model that predicts per step, one array of
   *   targets per sequence, one per real step. A non-finite target needs a
   *   `sampleWeight` of 0.
   * @param {Object} [options]
   * @param {number} [options.epochs=100] - passes over the training rows; for
   *   L-BFGS, the maximum number of iterations. With `resume`, the total.
   * @param {number} [options.batchSize=32] - rows per update (L-BFGS uses every row)
   * @param {'adam'|'sgd'|'momentum'|'rmsprop'|'lbfgs'} [options.optimizer='adam'] -
   *   by mini-batch, or L-BFGS on the full batch (no dropout, no `workers`)
   * @param {number} [options.learningRate=1e-3] - of the mini-batch optimizers
   * @param {Object} [options.optimizerOptions] - passed to opt's update rule
   *   (`beta1`, `beta2`, `momentum`, …), or to L-BFGS
   * @param {number} [options.tol=1e-6] - L-BFGS's convergence tolerance
   * @param {number[]} [options.sampleWeight] - one weight per row (per
   *   sequence, or an array per step, for targets per step); 0 leaves a row
   *   out, as for a missing target
   * @param {number} [options.validationSplit=0] - the fraction of rows held
   *   out for validation, picked at random
   * @param {[number[]|number[][]|number[][][], number[]|number[][]|number[][][], number[]?]} [options.validationData] -
   *   `[X, y]` or `[X, y, sampleWeight]` to validate on, in place of a split (not both)
   * @param {Object<string, (yTrue: any[], yPred: any[]) => number>} [options.metrics] -
   *   computed each epoch on the validation rows (so with `validationSplit`
   *   or `validationData`), on the targets' scale, and logged under their
   *   names; `yPred` is what `predict` returns
   * @param {Array<Object>} [options.callbacks] - from `nn.callbacks`, or objects with
   *   `onEpochEnd(epoch, logs, ctx)` and optionally `onTrainEnd(ctx)`,
   *   `getState()` and `setState(state)`; `ctx` is `{ model, optimizerOptions, stop(reason) }`
   * @param {(epoch: number, logs: Object<string, number>, ctx: Object) => void} [options.onEpochEnd] -
   *   called after each epoch (`epoch` from 0), after the callbacks, with
   *   `logs` `{ loss, valLoss?, ...metrics }` and `ctx` as for callbacks
   * @param {number} [options.clipNorm] - scale each batch's gradient down to
   *   this global norm when it is larger
   * @param {boolean} [options.shuffle=true] - shuffle the training rows every epoch
   * @param {AbortSignal} [options.signal] - stops training at the end of the
   *   epoch, with `stopped: 'aborted'`
   * @param {boolean} [options.verbose=false] - log each epoch's loss to the console
   * @param {number} [options.precision=1] - `τ` in concrete dropout's regularizers
   * @param {(checkpoint: Object, epoch: number) => void} [options.onCheckpoint] -
   *   receives the training state as JSON data at the end of an epoch, to
   *   pass back as `resume`; `checkpoint.model` is the model's `toJSON()`
   * @param {number} [options.checkpointEvery=1] - epochs between checkpoints;
   *   the last epoch always has one
   * @param {Object} [options.resume] - a checkpoint to continue from:
   *   `nn.fromJSON(checkpoint.model).fit(X, y, { ...sameOptions, resume: checkpoint })`.
   *   Needs the same data, optimizer, batch size and shuffle, and fresh
   *   callbacks of the same kinds; ends as an uninterrupted run would.
   * @param {number|'auto'} [options.workers=1] - data-parallel: each batch's
   *   gradient computed by this many workers on shards of its rows; `'auto'`
   *   is the cores but one. Not with L-BFGS.
   * @param {string|URL|Array<string|URL>} [options.setup] - with workers:
   *   modules every worker imports, which register custom code (see `fitMany`)
   * @param {() => (Worker|Promise<Worker>)} [options.createWorker] - with
   *   workers: starts one worker (see `fitMany`)
   * @param {string|URL} [options.workerModule] - with workers: the module a
   *   worker imports, which exports `serveWorker`; nn's own by default
   * @returns {Promise<{ loss: number[], valLoss?: number[], epochs: number, stopped: string|null, workers?: number, [metric: string]: any }>}
   *   the history: the training loss per epoch, `valLoss` with validation
   *   data, one array per metric, the epochs run, why training stopped early
   *   (`'aborted'`, `'converged'`, a callback's reason) or null, and with
   *   `workers` the number that ran (0 when none could start)
   * @example
   * const history = await model.fit(X, y, {
   *   epochs: 200, batchSize: 32, validationSplit: 0.2,
   *   callbacks: [nn.callbacks.earlyStopping({ patience: 20 })],
   * });
   * history.valLoss.at(-1);
   */
  fit(X, y, options = {}) {
    return runFit(this, X, y, options);
  }

  /**
   * `fit`, blocking: the same loop, options and history, without yielding to
   * the event loop, for a caller whose contract is synchronous. No `workers`.
   * @param {number[]|number[][]|number[][][]} X
   * @param {number[]|number[][]|number[][][]} y
   * @param {Parameters<Model['fit']>[2]} [options] - as for `fit`
   * @returns {Awaited<ReturnType<Model['fit']>>} the history
   */
  fitSync(X, y, options = {}) {
    return runFitSync(this, X, y, options);
  }

  /**
   * The loss on `(X, y)` in inference mode, on the standardized scale when
   * `normalizeY`. With `metrics`, the same `{ name: (yTrue, yPred) => number }`
   * map `fit` takes, `{ loss, ...metrics }`, the metrics on the prediction
   * scale, as `fit` logs them for validation data.
   * @param {number[]|number[][]|number[][][]} X
   * @param {number[]|number[][]|number[][][]} y
   * @param {Object} [options]
   * @param {number[]} [options.sampleWeight]
   * @param {Object<string, (yTrue: any[], yPred: any[]) => number>} [options.metrics]
   * @returns {any} the loss, a number; with `metrics`, `{ loss, ...metrics }`
   */
  evaluate(X, y, { sampleWeight, metrics } = {}) {
    const feed = this.targetFeed(this.inputFeed(X, 'evaluate'), y, sampleWeight, 'evaluate');
    const loss = this.compiled('eval').value(this.params, feed);
    if (!metrics) return loss;
    const pred = this.predict(X);
    const yTrue = this.sequenceOutput ? y : y.map((v) => (Array.isArray(v) && v.length === 1 ? v[0] : v));
    const out = { loss };
    for (const [k, fn] of Object.entries(metrics)) out[k] = fn(yTrue, pred);
    return out;
  }

  /** The inputs plus `{ y, w }` for a loss, with `y` standardized when the model does that. @private */
  targetFeed(inputs, y, sampleWeight, what) {
    const n = inputs.X.shape[0];
    if (!Array.isArray(y) || y.length === 0) throw new Error(`${what}: y: expected a non-empty array of rows`);
    if (y.length !== n) throw new Error(`${what}: ${n} rows of X but ${y.length} of y`);
    if (this.sequenceOutput) return this.stepFeed(inputs, y, sampleWeight, what);
    if (this.loss.head === 'softmax') return this.classFeed(inputs, y, sampleWeight, what);
    return this.rowTargets(inputs, y, sampleWeight, what);
  }

  /**
   * Targets per step: `y[i]` holds one target per real step of sequence `i`,
   * and `sampleWeight[i]` is a weight for the sequence or one per step.
   * Padded steps become missing targets with weight zero, so the loss's
   * weighted mean runs over the real steps only.
   * @private
   */
  stepFeed(inputs, y, sampleWeight, what) {
    const [n, T] = inputs.X.shape;
    const lengths = this.sequenceLengths(inputs);
    if (sampleWeight !== undefined && sampleWeight.length !== n) {
      throw new Error(`${what}: sampleWeight needs one weight (or one array of weights) per sequence (got ${sampleWeight.length}, expected ${n})`);
    }
    const first = y[0]?.[0];
    const pad = Array.isArray(first) || first instanceof Float64Array ? new Array(first.length).fill(NaN) : NaN;
    const yFlat = new Array(n * T);
    const wFlat = new Array(n * T);
    for (let i = 0; i < n; i++) {
      const yi = y[i];
      const L = lengths[i];
      if (!Array.isArray(yi) || yi.length !== L) {
        throw new Error(`${what}: y: sequence ${i} needs one target per step, ${L}; got ${Array.isArray(yi) ? yi.length : typeof yi}`);
      }
      const wi = sampleWeight ? sampleWeight[i] : 1;
      if (Array.isArray(wi) && wi.length !== L) throw new Error(`${what}: sampleWeight[${i}] has ${wi.length} weights for ${L} steps`);
      for (let t = 0; t < T; t++) {
        const at = i * T + t;
        const w = t < L ? (Array.isArray(wi) ? wi[t] : wi) : 0;
        if (typeof w !== 'number' || !Number.isFinite(w) || w < 0) {
          throw new Error(`${what}: sampleWeight for sequence ${i}, step ${t} must be finite and >= 0, got ${w}`);
        }
        yFlat[at] = t < L ? yi[t] : pad;
        wFlat[at] = w;
      }
    }
    const flat = { X: { shape: [n * T] } };
    const rowName = (r) => `sequence ${Math.floor(r / T)}, step ${r % T}`;
    const feed = this.loss.head === 'softmax'
      ? this.classFeed(flat, yFlat, wFlat, what, rowName)
      : this.rowTargets(flat, yFlat, wFlat, what, rowName);
    return {
      ...inputs,
      y: { data: feed.y.data, shape: [n, T, feed.y.shape[1]] },
      w: { data: feed.w.data, shape: [n, T, feed.w.shape[1]] },
    };
  }

  /** Targets per row: a number, or a row of numbers, each. @private */
  rowTargets(inputs, y, sampleWeight, what, rowName = (i) => `row ${i}`) {
    const n = inputs.X.shape[0];
    const is2d = Array.isArray(y[0]) || y[0] instanceof Float64Array;
    const m = is2d ? y[0].length : 1;
    const want = this.loss.outputs(m);
    if (this.outputWidth !== want) {
      throw new Error(`${what}: the ${this.loss.lossName} loss on ${m} target${m === 1 ? '' : 's'} needs ${want} output column${want === 1 ? '' : 's'}, the model has ${this.outputWidth}`);
    }
    if (sampleWeight !== undefined) {
      if (!Array.isArray(sampleWeight) && !(sampleWeight instanceof Float64Array)) {
        throw new Error(`${what}: sampleWeight must be an array`);
      }
      if (sampleWeight.length !== n) {
        throw new Error(`${what}: sampleWeight needs one weight per row (got ${sampleWeight.length}, expected ${n})`);
      }
    }
    const yData = new Float64Array(n * m);
    const wData = new Float64Array(n * m);
    for (let i = 0; i < n; i++) {
      const wi = sampleWeight ? sampleWeight[i] : 1;
      if (typeof wi !== 'number' || !Number.isFinite(wi) || wi < 0) {
        throw new Error(`${what}: sampleWeight[${i}] must be finite and >= 0, got ${wi}`);
      }
      let row;
      if (is2d) {
        row = y[i];
        if (row === null || row === undefined || typeof row.length !== 'number') {
          throw new Error(`${what}: y: ${rowName(i)} must be an array`);
        }
        if (row.length !== m) throw new Error(`${what}: y: ${rowName(i)} has ${row.length} values, expected ${m}`);
      } else {
        if (Array.isArray(y[i]) || y[i] instanceof Float64Array) {
          throw new Error(`${what}: y: ${rowName(i)} has ${y[i].length} values, expected 1`);
        }
        row = [y[i]];
      }
      for (let j = 0; j < m; j++) {
        const raw = row[j];
        const finite = typeof raw === 'number' && Number.isFinite(raw);
        if (!finite) {
          if (wi > 0) {
            throw new Error(`${what}: non-finite target ${raw} at ${rowName(i)}${m > 1 ? `, column ${j}` : ''} with positive weight ${wi}`);
          }
          // Mask zero-weighted missing targets to 0 so NaN * 0 never poisons the loss.
          yData[i * m + j] = 0;
        } else {
          yData[i * m + j] = this.yStats ? (raw - this.yStats.mean[j]) / this.yStats.sd[j] : raw;
        }
        wData[i * m + j] = wi;
      }
    }
    return {
      ...inputs,
      y: { data: yData, shape: [n, m] },
      w: { data: wData, shape: [n, m] },
    };
  }

  /**
   * Targets for a softmax head: class labels `0 … K−1`, one per row, become
   * one-hot rows; rows of `K` probabilities are taken as they are. A missing
   * label (not finite) is allowed with a zero weight, as for regression.
   * @private
   */
  classFeed(inputs, y, sampleWeight, what, rowName = (i) => `row ${i}`) {
    const n = inputs.X.shape[0];
    const K = this.outputWidth;
    if (sampleWeight !== undefined && sampleWeight.length !== n) {
      throw new Error(`${what}: sampleWeight needs one weight per row (got ${sampleWeight.length}, expected ${n})`);
    }
    const yData = new Float64Array(n * K);
    const wData = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const wi = sampleWeight ? sampleWeight[i] : 1;
      if (typeof wi !== 'number' || !Number.isFinite(wi) || wi < 0) {
        throw new Error(`${what}: sampleWeight[${i}] must be finite and >= 0, got ${wi}`);
      }
      wData[i] = wi;
      // fit hands targets over as rows; a row of one is a label (K is at least 2).
      const row = (Array.isArray(y[i]) || y[i] instanceof Float64Array) && y[i].length === 1 ? y[i][0] : y[i];
      if (Array.isArray(row) || row instanceof Float64Array) {
        if (row.length !== K) throw new Error(`${what}: y: ${rowName(i)} has ${row.length} probabilities, the model has ${K} classes`);
        for (let k = 0; k < K; k++) {
          if (!Number.isFinite(row[k]) || row[k] < 0) throw new Error(`${what}: y: ${rowName(i)} must hold probabilities, got ${row[k]}`);
          yData[i * K + k] = row[k];
        }
      } else if (Number.isInteger(row) && row >= 0 && row < K) {
        yData[i * K + row] = 1;
      } else if (!(typeof row === 'number' && !Number.isFinite(row) && wi === 0)) {
        throw new Error(`${what}: y: ${rowName(i)} is ${row}; expected a class label 0 to ${K - 1}, or ${K} probabilities`);
      }
    }
    return { ...inputs, y: { data: yData, shape: [n, K] }, w: { data: wData, shape: [n, 1] } };
  }

  /**
   * Predict, on the targets' scale.
   *
   * `predict(X)` is the point prediction, dropout off: a flat array for one
   * mean column, rows otherwise. What a value is follows the loss: the mean
   * (`mse`, `mae`, `huber`, and the first column of `gaussianNLL` and
   * `studentTNLL`), the rate (`poissonNLL`), `P(y = 1)`
   * (`binaryCrossEntropy`), a row of class probabilities (`crossEntropy`).
   * For a model that predicts per step, one array per sequence, of its real
   * steps.
   *
   * `predict(X, { samples: k, seed })` runs `k` passes with dropout on (Monte
   * Carlo dropout) and returns `{ mean, std, epistemic, aleatoric }`, arrays
   * shaped as the point prediction: the passes' mean, the spread of the
   * passes (epistemic), a Gaussian head's noise averaged in variance
   * (aleatoric, else 0), and `std = √(epistemic² + aleatoric²)`.
   *
   * `predict(X, { returnStd: true })` on a Gaussian head (`gaussianNLL`,
   * `studentTNLL`) returns `{ mean, std }`, `std` the noise column alone.
   *
   * Rows go through in chunks of `batchSize`: the compiled pass keeps a value
   * per node for the rows it was given, which for a layer unrolled over many
   * steps is large. By default a chunk holds 128 rows, or fewer for sequences,
   * so that it holds at most 4096 steps: 40 sequences of 100 steps. Speed does
   * not depend on it. Rows are independent, so the chunking changes no value.
   *
   * @overload
   * @param {number[]|number[][]|number[][][]} X - rows, or sequences, as for `fit`
   * @param {{ batchSize?: number }} [options]
   * @returns {any[]} a number per row for one mean column, a row of numbers otherwise
   * @example
   * model.predict([[0.5, 0.2], [0.1, 0.9]]);       // [ŷ₁, ŷ₂], for one output column
   * model.predict([[0.5, 0.2]], { samples: 200 }); // { mean: [ŷ], std: [s], epistemic: [e], aleatoric: [a] }
   */
  /**
   * Monte Carlo dropout: `samples` passes with dropout on.
   * @overload
   * @param {number[]|number[][]|number[][][]} X
   * @param {{ samples: number, seed?: number, batchSize?: number }} options - `seed`
   *   for the masks, else drawn from the model's generator
   * @returns {{ mean: any[], std: any[], epistemic: any[], aleatoric: any[] }}
   */
  /**
   * A Gaussian head's mean and noise.
   * @overload
   * @param {number[]|number[][]|number[][][]} X
   * @param {{ returnStd: true, batchSize?: number }} options
   * @returns {{ mean: any[], std: any[] }}
   */
  predict(X, { samples, seed, returnStd = false, batchSize } = {}) {
    if (batchSize !== undefined && !(Number.isInteger(batchSize) && batchSize >= 1)) {
      throw new Error(`predict: batchSize must be a positive integer, got ${batchSize}`);
    }
    const inputs = this.inputFeed(X, 'predict');
    const n = inputs.X.shape[0];
    if (batchSize === undefined) batchSize = chunkRows(inputs);
    // With targets per step every step is an output row; they are grouped back
    // per sequence, each trimmed to its real steps, at the end.
    const steps = this.sequenceOutput ? inputs.X.shape[1] : 1;
    const lengths = this.sequenceOutput ? this.sequenceLengths(inputs) : null;
    const N = n * steps;
    const flatRaw = (raw) => (this.sequenceOutput ? raw.flat() : raw);
    const group = (list) => (lengths ? lengths.map((L, i) => list.slice(i * steps, i * steps + L)) : list);
    if (!samples) {
      const out = this.decode(flatRaw(this.forwardRows('forward', inputs, batchSize)));
      if (returnStd) {
        if (!out.sd) throw new Error('returnStd needs a Gaussian head; this model predicts no noise');
        return { mean: group(out.mean), std: group(out.sd) };
      }
      return group(out.mean);
    }
    const rng = createRng(seed ?? this.rng.int());
    const { head } = this.loss;
    const width = ['gaussian', 'logRate', 'logit'].includes(head) ? 1 : this.outputWidth;
    const means = new Float64Array(N * width);
    const epistemic = new Float64Array(N * width);
    const aleatoric = new Float64Array(N * width);
    for (let s = 0; s < samples; s++) {
      // Masks for every row at once, then chunked: the draws do not depend on batchSize.
      const feed = { ...inputs, ...drawStochastic(this, n, rng, inputs.X.shape[1]) };
      const raw = flatRaw(this.forwardRows('forwardMC', feed, batchSize));
      const { mean, sd } = this.decode(raw);
      const count = s + 1;
      const pastWeight = Math.sqrt(s / count);
      const drawWeight = 1 / Math.sqrt(count);
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < width; j++) {
          const index = i * width + j;
          const value = width === 1 ? mean[i] : mean[i][j];
          const delta = value - means[index];
          means[index] += delta / count;
          // Update the population variance in standard deviation units.
          // This avoids squaring large, finite rates or subtracting moments.
          epistemic[index] = Math.hypot(
            pastWeight * epistemic[index], pastWeight * drawWeight * delta,
          );
        }
        if (sd) aleatoric[i] = Math.hypot(pastWeight * aleatoric[i], drawWeight * sd[i]);
      }
    }
    const shape = (values) => group(width === 1 ? Array.from(values) : Array.from(
      { length: N }, (_, i) => Array.from(values.subarray(i * width, (i + 1) * width)),
    ));
    return {
      mean: shape(means),
      std: shape(epistemic.map((spread, i) => Math.hypot(spread, aleatoric[i]))),
      epistemic: shape(epistemic),
      aleatoric: shape(aleatoric),
    };
  }

  /** A compiled forward pass over `feed`, `batchSize` rows at a time: the raw output rows. @private */
  forwardRows(which, feed, batchSize) {
    const n = feed.X.shape[0];
    const run = this.compiled(which);
    if (n <= batchSize) return run.value(this.params, feed);
    const out = [];
    for (let a = 0; a < n; a += batchSize) {
      const b = Math.min(n, a + batchSize);
      const chunk = {};
      for (const [k, t] of Object.entries(feed)) {
        const d = t.data.length / t.shape[0];
        chunk[k] = { data: t.data.subarray(a * d, b * d), shape: [b - a, ...t.shape.slice(1)] };
      }
      for (const row of run.value(this.params, chunk)) out.push(row);
    }
    return out;
  }

  /** Raw output rows back on the target scale, per the loss head. @private */
  decodeRaw(out) {
    const rows = out.map((r) => r.slice());
    if (!this.yStats) return rows;
    const { mean, sd } = this.yStats;
    for (const r of rows) {
      if (this.loss.head === 'gaussian') {
        r[0] = r[0] * sd[0] + mean[0];
        r[1] += Math.log(sd[0]);
      } else {
        for (let j = 0; j < r.length; j++) r[j] = r[j] * sd[j] + mean[j];
      }
    }
    return rows;
  }

  /** `{ mean, sd? }` from raw output rows: mean as a flat array for one column. @private */
  decode(out) {
    const rows = this.decodeRaw(out);
    if (this.loss.head === 'gaussian') return { mean: rows.map((r) => r[0]), sd: rows.map((r) => Math.exp(r[1])) };
    if (this.loss.head === 'logRate') return { mean: rows.map((r) => Math.exp(r[0])) };
    if (this.loss.head === 'logit') return { mean: rows.map((r) => 1 / (1 + Math.exp(-r[0]))) };
    if (this.loss.head === 'softmax') return { mean: rows.map(softmaxRow) };
    return { mean: rows[0].length === 1 ? rows.map((r) => r[0]) : rows };
  }

  /**
   * d mean / d x at one row, through grad's `jacobian`: a flat array for one
   * mean column, one row per mean column otherwise, on the target scale.
   * Vector inputs only.
   * @param {number[]} x - one row
   * @returns {any[]} `[d]`, or `[k, d]` for `k` mean columns (classes for `crossEntropy`)
   */
  predictGradient(x) {
    if (this.inputShape.length !== 1) throw new Error('predictGradient: not available for sequence inputs in this version');
    const d = this.inputShape[0];
    if (!Array.isArray(x) || x.length !== d) throw new Error(`predictGradient: expected one row of ${d} features`);
    const paramVars = {};
    for (const [k, v] of Object.entries(this.params)) paramVars[k] = variable(v);
    const k = this.outputWidth;
    const J = jacobian((xv) => reshape(this.forward(paramVars, { X: reshape(xv, [1, d]) }, false), [k]))(x);
    const sd = (j) => (this.yStats ? this.yStats.sd[j] : 1);
    if (this.loss.head === 'gaussian') return J[0].map((g) => g * sd(0));
    if (this.loss.head === 'softmax') {
      // d p_k = p_k (d z_k − Σ_j p_j d z_j)
      const p = softmaxRow(this.compiled('forward').value(this.params, { X: rowsTensor([x], d, 'predictGradient') })[0]);
      const avg = J[0].map((_, c) => J.reduce((a, row, j) => a + p[j] * row[c], 0));
      return J.map((row, k) => row.map((g, c) => p[k] * (g - avg[c])));
    }
    if (this.loss.head === 'logRate' || this.loss.head === 'logit') {
      // Through the link: d rate / d x = rate · d logRate / d x; d p / d x = p (1 - p) · d logit / d x.
      const out = this.decode(this.compiled('forward').value(this.params, { X: rowsTensor([x], d, 'predictGradient') })).mean[0];
      const chain = this.loss.head === 'logRate' ? out : out * (1 - out);
      return J[0].map((g) => g * chain);
    }
    const rows = J.map((row, j) => row.map((g) => g * sd(j)));
    return k === 1 ? rows[0] : rows;
  }

  /**
   * A fresh model on the same graph and options, untrained, with new weights
   * from `seed`.
   * @param {Object} [options]
   * @param {number} [options.seed] - drawn from this model's generator when absent
   * @returns {Model}
   */
  clone({ seed } = {}) {
    return new Model(this.input, this.output, { ...this.options, seed: seed ?? this.rng.int() });
  }

  /**
   * A copy of the parameters, `{ key: { data, shape } }`.
   * @returns {Object<string, { data: Float64Array, shape: number[] }>}
   */
  getParams() {
    const out = {};
    for (const [k, v] of Object.entries(this.params)) out[k] = { data: Float64Array.from(v.data), shape: v.shape.slice() };
    return out;
  }

  /**
   * Write parameters in place; keys and sizes must match.
   * @param {Object<string, { data: ArrayLike<number> }|ArrayLike<number>>} map - as `getParams` returns
   * @returns {this}
   */
  setParams(map) {
    for (const [k, v] of Object.entries(this.params)) {
      const src = map[k];
      if (!src) throw new Error(`setParams: missing "${k}"`);
      const data = src.data ?? src;
      if (data.length !== v.data.length) throw new Error(`setParams: "${k}" has ${data.length} values, expected ${v.data.length}`);
      v.data.set(data);
    }
    return this;
  }

  /**
   * Layers, output shapes and parameter counts, as text: a line per layer,
   * with concrete dropout's learned rates.
   * @returns {string}
   */
  summary() {
    const into = this.inputShape.length === 1 ? `${this.inputShape[0]} features` : `sequences [${this.inputShape.map((d) => d ?? 'T').join('×')}]`;
    const out = this.sequenceOutput ? `${this.outputWidth} per step` : `${this.outputWidth}`;
    const lines = [`${this.name}: ${into} in, ${out} out, seed ${this.seed}`];
    const width = Math.max(...this.layers.map((l) => l.name.length), 5);
    for (const t of [...this.tensors].sort((a, b) => a.id - b.id)) {
      if (!t.layer) continue;
      const lp = this.layerParams(this.params, t.layer);
      const count = Object.values(lp).reduce((a, p) => a + p.data.length, 0);
      let extra = t.layer.type === 'concreteDropout' ? `  p = ${t.layer.rate(lp).map((p) => p.toFixed(3)).join(', ')}` : '';
      if (Object.keys(lp).some((k) => this.fixed.has(`${t.layer.name}/${k}`))) extra += ', fixed';
      lines.push(`  ${t.layer.name.padEnd(width)}  ${t.layer.type.padEnd(15)} [${t.shape.map((d) => d ?? 'T').join('×')}]  ${count} params${extra}`);
    }
    const fixed = [...this.fixed].reduce((a, k) => a + this.params[k].data.length, 0);
    lines.push(`  ${this.nParams} parameters${fixed ? ` (${fixed} fixed)` : ''}${this.yStats ? ', targets standardized' : ''}`);
    return lines.join('\n');
  }

  /**
   * The architecture, the parameters and the target statistics, as data:
   * `JSON.stringify(model)` writes it, `nn.fromJSON` rebuilds the model.
   * Format `nn/1` when nn 0.1 could rebuild the model, `nn/2` otherwise.
   * @returns {{ format: 'nn/1'|'nn/2', name: string, seed: number, options: Object, layers: Object[], tensors: Object[], output: number, params: Object<string, { data: number[], shape: number[] }>, yStats: { mean: number[], sd: number[] }|null }}
   */
  toJSON() {
    // Tensors in creation order: a tensor is always created after its inputs,
    // and `fromJSON` replaying that order recreates the same names and summary.
    const tensors = [...this.tensors].sort((a, b) => a.id - b.id);
    const layerIndex = new Map(this.layers.map((l, i) => [l, i]));
    const tensorIndex = new Map(tensors.map((t, i) => [t, i]));
    // A function in a config (a dense layer's activation) is saved by the
    // name it was registered under, as a lambda layer's is.
    let savedFunctions = false;
    const layerJSON = (l) => {
      const config = { ...l.config, name: l.name };
      for (const [k, v] of Object.entries(config)) {
        if (typeof v !== 'function') continue;
        const name = LAMBDA_NAMES.get(v);
        if (!name) {
          throw new Error(`toJSON: layer ${l.name}'s ${k} is a function, which JSON cannot hold. Register it with `
            + `nn.registerLambda(name, fn) so it is saved by name, or use one of the named ${k}s`);
        }
        config[k] = { lambda: name };
        savedFunctions = true;
      }
      const j = { type: l.type, name: l.name, config };
      if (l.type === 'concreteDropout' || l.type === 'bidirectional') j.inner = layerJSON(l.inner);
      return j;
    };
    // nn/1 readers (nn 0.1) know vectors per row and the 0.1 layers; write
    // nn/2 only for a model they could not rebuild.
    // A loss's arguments (huber's delta) are nn/2: nn 0.1 would reload the default.
    const lossArgs = this.loss.lossName ? savedLossArgs(this.loss) : null;
    const layers = this.layers.map(layerJSON);
    const v2 = savedFunctions || tensors.some((t) => t.shape.length !== 1) || this.layers.some((l) => !NN1_TYPES.has(l.type)) ||
      (this.loss.lossName && !NN1_LOSSES.has(this.loss.lossName)) || lossArgs !== null;
    return {
      format: v2 ? 'nn/2' : 'nn/1',
      name: this.name,
      seed: this.seed,
      options: { loss: this.loss.lossName ?? null, ...(lossArgs ? { lossArgs } : {}), normalizeY: this.options.normalizeY },
      layers,
      tensors: tensors.map((t) => ({ shape: t.shape, layer: t.layer ? layerIndex.get(t.layer) : null, inputs: t.inputs.map((i) => tensorIndex.get(i)) })),
      output: tensorIndex.get(this.output),
      params: Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, { data: Array.from(v.data), shape: v.shape }])),
      yStats: this.yStats,
    };
  }
}

/**
 * A layer's result must be a Var of the shape it declared, per row. Caught
 * here, by name, rather than as a mismatch three layers further on: a lambda
 * without its `outputShape`, or a custom layer whose `outputShape` and
 * `compute` disagree.
 */
function checkComputed(t, v, n) {
  const who = `${t.layer.name} (${t.layer.type})`;
  if (!v || !Array.isArray(v.shape) || !(v.data instanceof Float64Array)) {
    throw new Error(`${who}: compute must return a grad Var, got ${v === null ? 'null' : typeof v}`);
  }
  const row = v.shape.slice(1);
  const fits = v.shape[0] === n && row.length === t.shape.length && row.every((d, i) => t.shape[i] === null || t.shape[i] === d);
  if (!fits) {
    const hint = t.layer.type === 'lambda' ? '; give the lambda its outputShape' : '';
    throw new Error(`${who}: computed ${shapeText(v.shape)} for a batch of ${n}, but declared ${shapeText(t.shape)} per row${hint}`);
  }
}

/** Per row, the step each step comes from when the row is read backward: `L − 1 − t`, padding in place. */
function reverseIndex(feed, lengths) {
  const [n, T] = feed.X.shape;
  const data = new Float64Array(n * T);
  for (let i = 0; i < n; i++) for (let t = 0; t < T; t++) data[i * T + t] = t < lengths[i] ? lengths[i] - 1 - t : t;
  return { data, shape: [n, T] };
}

/** Class probabilities from a row of logits. */
function softmaxRow(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Tensors reachable from `root`, parents before children. */
function topo(root) {
  const order = [];
  const seen = new Set();
  const stack = [[root, false]];
  while (stack.length) {
    const [t, expanded] = stack.pop();
    if (expanded) {
      order.push(t);
      continue;
    }
    if (seen.has(t)) continue;
    seen.add(t);
    stack.push([t, true]);
    for (const i of t.inputs) if (!seen.has(i)) stack.push([i, false]);
  }
  return order;
}

/**
 * A model from the input tensor to the output tensor, the functional API:
 * apply layers to `nn.input(…)`, then `nn.model(x, out, options)`.
 * @param {Tensor} input - from `nn.input`
 * @param {Tensor} output - a vector per row, or per step of the input sequence
 * @param {Object} [options]
 * @param {Function|string} [options.loss='mse'] - a built-in loss by name
 *   (`'mse'`, `'mae'`, `'huber'`, `'gaussianNLL'` on `[mean, log sd]`,
 *   `'studentTNLL'`, `'poissonNLL'` on a log-rate, `'binaryCrossEntropy'` on
 *   a logit, `'crossEntropy'` on one logit per class), one from `nn.losses`
 *   (`nn.losses.huber(0.5)`), a name given to `registerLoss`, or a function
 *   `(yPred, yTrue, w) => Var`
 * @param {boolean} [options.normalizeY=false] - standardize the targets in
 *   `fit` and undo it in `predict` (mean and Gaussian heads)
 * @param {number} [options.seed] - for initialization, shuffles, masks and
 *   noise; from the clock when absent
 * @param {string} [options.name='model']
 * @returns {Model}
 * @example
 * const x = nn.input(2);
 * const h = nn.dense(32, { activation: 'relu' })(x);
 * const model = nn.model(x, nn.dense(1)(h), { loss: 'mse', seed: 1 });
 * await model.fit(X, y, { epochs: 50 });
 * model.predict([[0.5, 0.2]]);   // [number]
 */
export const model = (input, output, options) => new Model(input, output, options);
