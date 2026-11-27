/**
 * A model: a traced graph, the parameters it owns, and the compiled
 * objectives it evaluates through. See docs/DESIGN-0.1.md, sections 5.2 to
 * 5.9.
 */

import { add, compile, jacobian, reshape, variable } from '@tangent.to/grad';
import { createRng } from '@tangent.to/proba';
import { Layer, Tensor } from './graph.js';
import { fit as runFit, fitSync as runFitSync, drawStochastic } from './fit.js';
import { losses as builtinLosses, mse } from './losses.js';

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

function resolveLoss(loss) {
  if (typeof loss === 'function') return loss;
  if (typeof loss === 'string') {
    const found = builtinLosses[loss];
    if (!found) throw new Error(`unknown loss "${loss}"; one of ${Object.keys(builtinLosses).join(', ')}`);
    return found.lossName === loss && found.head ? found : found();
  }
  throw new Error('loss: expected a function or the name of a built-in loss');
}

export class Model {
  /**
   * @param {Tensor} input - the root tensor, from `nn.input`
   * @param {Tensor} output - the tensor to predict
   * @param {Object} [options]
   * @param {Function|string} [options.loss='mse']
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
    this.options = { loss: 'mse', normalizeY: false, name: 'model', ...options };
    this.name = this.options.name;
    this.loss = resolveLoss(this.options.loss ?? mse);
    if (this.options.normalizeY && !['mean', 'gaussian'].includes(this.loss.head)) {
      throw new Error(`normalizeY applies to a mean or a Gaussian head, not to ${this.loss.head}`);
    }
    this.input = input;
    this.output = output;
    this.rng = createRng(this.options.seed);
    this.seed = this.rng.seed;

    // Trace: tensors in topological order, layers in first-use order.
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
    this.params = {};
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
      if (built) for (const [k, v] of Object.entries(built)) this.params[`${t.layer.name}/${k}`] = v;
    }
    /** Feed keys the loop draws per batch: `{ key: { kind, p, shape } }`. */
    this.stochastic = {};
    for (const layer of this.layers) {
      const spec = layer.stochastic(this.layerInputShapes.get(layer), layer.name);
      if (spec) Object.assign(this.stochastic, spec);
    }
    this.hasRegularizers = this.layers.some((l) => l.regularizer !== Layer.prototype.regularizer);
    this.yStats = null;
    this._compiled = {};
  }

  get inputShape() {
    return this.input.shape;
  }
  get outputShape() {
    return this.output.shape;
  }
  get nParams() {
    return Object.values(this.params).reduce((a, t) => a + t.data.length, 0);
  }
  get isStochastic() {
    return Object.keys(this.stochastic).length > 0;
  }

  /** This layer's parameters out of the flat map, keyed by their own names. */
  layerParams(map, layer) {
    const out = {};
    const prefix = `${layer.name}/`;
    for (const k of Object.keys(map)) if (k.startsWith(prefix)) out[k.slice(prefix.length)] = map[k];
    return out;
  }

  /**
   * The graph on Vars. `feed.X` is the batch; masks and noise are under the
   * keys `stochastic` lists.
   */
  forward(paramVars, feedVars, training) {
    const values = new Map([[this.input.id, feedVars.X]]);
    const n = feedVars.X.shape[0];
    for (const t of this.tensors) {
      if (!t.layer) continue;
      const ctx = { training, feed: feedVars, name: t.layer.name, n };
      values.set(t.id, t.layer.compute(this.layerParams(paramVars, t.layer), t.inputs.map((i) => values.get(i.id)), ctx));
    }
    return values.get(this.output.id);
  }

  /** The training objective: loss plus regularizers, dropout on. */
  objective(paramVars, feedVars) {
    let L = this.loss(this.forward(paramVars, feedVars, true), feedVars.y, feedVars.w);
    for (const layer of this.layers) {
      const r = layer.regularizer(this.layerParams(paramVars, layer), feedVars, layer.name);
      if (r) L = add(L, r);
    }
    return L;
  }

  /** Compiled objectives, built once each. */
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
   * Train. See `fit` in fit.js for the options; returns the history.
   * @returns {Promise<Object>}
   */
  fit(X, y, options = {}) {
    return runFit(this, X, y, options);
  }

  /** The same loop, blocking: for a caller whose contract is synchronous. */
  fitSync(X, y, options = {}) {
    return runFitSync(this, X, y, options);
  }

  /** The loss on `(X, y)` in inference mode, on the standardized scale when `normalizeY`. */
  evaluate(X, y, { sampleWeight } = {}) {
    const feed = this.targetFeed(rowsTensor(X, this.inputShape[0], 'evaluate'), y, sampleWeight, 'evaluate');
    return this.compiled('eval').value(this.params, feed);
  }

  /** `{ X, y, w }` for a loss, with `y` standardized when the model does that. */
  targetFeed(Xt, y, sampleWeight, what) {
    const n = Xt.shape[0];
    if (!Array.isArray(y) || y.length === 0) throw new Error(`${what}: y: expected a non-empty array of rows`);
    if (y.length !== n) throw new Error(`${what}: ${n} rows of X but ${y.length} of y`);
    const is2d = Array.isArray(y[0]) || y[0] instanceof Float64Array;
    const m = is2d ? y[0].length : 1;
    const want = this.loss.outputs(m);
    if (this.outputShape[0] !== want) {
      throw new Error(`${what}: the ${this.loss.lossName} loss on ${m} target${m === 1 ? '' : 's'} needs ${want} output column${want === 1 ? '' : 's'}, the model has ${this.outputShape[0]}`);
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
          throw new Error(`${what}: y: row ${i} must be an array`);
        }
        if (row.length !== m) throw new Error(`${what}: y: row ${i} has ${row.length} values, expected ${m}`);
      } else {
        if (Array.isArray(y[i]) || y[i] instanceof Float64Array) {
          throw new Error(`${what}: y: row ${i} has ${y[i].length} values, expected 1`);
        }
        row = [y[i]];
      }
      for (let j = 0; j < m; j++) {
        const raw = row[j];
        const finite = typeof raw === 'number' && Number.isFinite(raw);
        if (!finite) {
          if (wi > 0) {
            throw new Error(`${what}: non-finite target ${raw} at row ${i}${m > 1 ? `, column ${j}` : ''} with positive weight ${wi}`);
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
      X: Xt,
      y: { data: yData, shape: [n, m] },
      w: { data: wData, shape: [n, m] },
    };
  }

  /**
   * Predict.
   *
   * `predict(X)` is the point prediction, dropout off: a flat array for one
   * mean column, rows otherwise. `predict(X, { samples: k, seed })` runs `k`
   * passes with dropout on and returns `{ mean, std, epistemic, aleatoric }`
   * on the prediction scale. Aleatoric spread comes from the Gaussian head.
   * `predict(X, { returnStd: true })` on a Gaussian head returns
   * `{ mean, std }` from the noise column alone.
   */
  predict(X, { samples, seed, returnStd = false } = {}) {
    const Xt = rowsTensor(X, this.inputShape[0], 'predict');
    const n = Xt.shape[0];
    if (!samples) {
      const out = this.decode(this.compiled('forward').value(this.params, { X: Xt }));
      if (returnStd) {
        if (!out.sd) throw new Error('returnStd needs a Gaussian head; this model predicts no noise');
        return { mean: out.mean, std: out.sd };
      }
      return out.mean;
    }
    const rng = createRng(seed ?? this.rng.int());
    const { head } = this.loss;
    const width = ['gaussian', 'logRate', 'logit'].includes(head) ? 1 : this.outputShape[0];
    const means = new Float64Array(n * width);
    const epistemic = new Float64Array(n * width);
    const aleatoric = new Float64Array(n * width);
    for (let s = 0; s < samples; s++) {
      const feed = { X: Xt, ...drawStochastic(this, n, rng) };
      const raw = this.compiled('forwardMC').value(this.params, feed);
      const { mean, sd } = this.decode(raw);
      const count = s + 1;
      const pastWeight = Math.sqrt(s / count);
      const drawWeight = 1 / Math.sqrt(count);
      for (let i = 0; i < n; i++) {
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
    const shape = (values) => width === 1 ? Array.from(values) : Array.from(
      { length: n }, (_, i) => Array.from(values.subarray(i * width, (i + 1) * width)),
    );
    return {
      mean: shape(means),
      std: shape(epistemic.map((spread, i) => Math.hypot(spread, aleatoric[i]))),
      epistemic: shape(epistemic),
      aleatoric: shape(aleatoric),
    };
  }

  /** Raw output rows back on the target scale, per the loss head. */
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

  /** `{ mean, sd? }` from raw output rows: mean as a flat array for one column. */
  decode(out) {
    const rows = this.decodeRaw(out);
    if (this.loss.head === 'gaussian') return { mean: rows.map((r) => r[0]), sd: rows.map((r) => Math.exp(r[1])) };
    if (this.loss.head === 'logRate') return { mean: rows.map((r) => Math.exp(r[0])) };
    if (this.loss.head === 'logit') return { mean: rows.map((r) => 1 / (1 + Math.exp(-r[0]))) };
    return { mean: rows[0].length === 1 ? rows.map((r) => r[0]) : rows };
  }

  /**
   * d mean / d x at one row, through grad's `jacobian`: a flat array for one
   * mean column, one row per mean column otherwise, on the target scale.
   */
  predictGradient(x) {
    const d = this.inputShape[0];
    if (!Array.isArray(x) || x.length !== d) throw new Error(`predictGradient: expected one row of ${d} features`);
    const paramVars = {};
    for (const [k, v] of Object.entries(this.params)) paramVars[k] = variable(v);
    const k = this.outputShape[0];
    const J = jacobian((xv) => reshape(this.forward(paramVars, { X: reshape(xv, [1, d]) }, false), [k]))(x);
    const sd = (j) => (this.yStats ? this.yStats.sd[j] : 1);
    if (this.loss.head === 'gaussian') return J[0].map((g) => g * sd(0));
    if (this.loss.head === 'logRate' || this.loss.head === 'logit') {
      // Through the link: d rate / d x = rate · d logRate / d x; d p / d x = p (1 - p) · d logit / d x.
      const out = this.decode(this.compiled('forward').value(this.params, { X: rowsTensor([x], d, 'predictGradient') })).mean[0];
      const chain = this.loss.head === 'logRate' ? out : out * (1 - out);
      return J[0].map((g) => g * chain);
    }
    const rows = J.map((row, j) => row.map((g) => g * sd(j)));
    return k === 1 ? rows[0] : rows;
  }

  /** A fresh model on the same graph, with new weights from `seed`. */
  clone({ seed } = {}) {
    return new Model(this.input, this.output, { ...this.options, seed: seed ?? this.rng.int() });
  }

  /** A copy of the parameters, `{ key: { data, shape } }`. */
  getParams() {
    const out = {};
    for (const [k, v] of Object.entries(this.params)) out[k] = { data: Float64Array.from(v.data), shape: v.shape.slice() };
    return out;
  }

  /** Write parameters in place; keys and sizes must match. */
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

  /** Layers, output shapes and parameter counts, as text. */
  summary() {
    const lines = [`${this.name}: ${this.inputShape[0]} features in, ${this.outputShape[0]} out, seed ${this.seed}`];
    const width = Math.max(...this.layers.map((l) => l.name.length), 5);
    for (const t of [...this.tensors].sort((a, b) => a.id - b.id)) {
      if (!t.layer) continue;
      const lp = this.layerParams(this.params, t.layer);
      const count = Object.values(lp).reduce((a, p) => a + p.data.length, 0);
      const extra = t.layer.type === 'concreteDropout' ? `  p = ${t.layer.rate(lp).map((p) => p.toFixed(3)).join(', ')}` : '';
      lines.push(`  ${t.layer.name.padEnd(width)}  ${t.layer.type.padEnd(15)} [${t.shape.join('×')}]  ${count} params${extra}`);
    }
    lines.push(`  ${this.nParams} parameters${this.yStats ? ', targets standardized' : ''}`);
    return lines.join('\n');
  }

  /** The architecture, the parameters and the target statistics, as data. */
  toJSON() {
    // Tensors in creation order: a tensor is always created after its inputs,
    // and `fromJSON` replaying that order recreates the same names and summary.
    const tensors = [...this.tensors].sort((a, b) => a.id - b.id);
    const layerIndex = new Map(this.layers.map((l, i) => [l, i]));
    const tensorIndex = new Map(tensors.map((t, i) => [t, i]));
    const layerJSON = (l) => {
      const j = { type: l.type, name: l.name, config: { ...l.config, name: l.name } };
      if (l.type === 'concreteDropout') j.inner = layerJSON(l.inner);
      return j;
    };
    return {
      format: 'nn/1',
      name: this.name,
      seed: this.seed,
      options: { loss: this.loss.lossName ?? null, normalizeY: this.options.normalizeY },
      layers: this.layers.map(layerJSON),
      tensors: tensors.map((t) => ({ shape: t.shape, layer: t.layer ? layerIndex.get(t.layer) : null, inputs: t.inputs.map((i) => tensorIndex.get(i)) })),
      output: tensorIndex.get(this.output),
      params: Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, { data: Array.from(v.data), shape: v.shape }])),
      yStats: this.yStats,
    };
  }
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

/** `nn.model(input, output, options)`. */
export const model = (input, output, options) => new Model(input, output, options);
