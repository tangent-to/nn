import { add, div, matmul, max, mean, mul, relu, reshape, sub, sum, transpose } from '@tangent.to/grad';
import { Layer, callable, shapeText } from '../graph.js';
import { activations } from './dense.js';
import { LayerNorm } from './normalization.js';

/** A large negative score: exp of it, shifted by a row's maximum, is exactly 0. */
const MASKED = -1e9;

function sequenceOf(type, shape) {
  if (shape.length !== 2) {
    throw new Error(`${type}: expects a sequence [steps, features] per row, got ${shapeText(shape)}; declare the input with nn.input([steps, features])`);
  }
  return shape;
}

function headsOf(type, heads, d) {
  if (d % heads !== 0) throw new Error(`${type}: ${heads} heads do not divide ${d} features; the features are split evenly between the heads`);
}

/** Glorot-uniform `[a, b]`. */
function glorot(a, b, rng) {
  const limit = Math.sqrt(6 / (a + b));
  const data = new Float64Array(a * b);
  for (let i = 0; i < data.length; i++) data[i] = (2 * rng.float() - 1) * limit;
  return { data, shape: [a, b] };
}
const zeros = (d) => ({ data: new Float64Array(d), shape: [d] });

function attentionParams(d, rng) {
  return {
    Wq: glorot(d, d, rng), Wk: glorot(d, d, rng), Wv: glorot(d, d, rng), Wo: glorot(d, d, rng),
    bq: zeros(d), bk: zeros(d), bv: zeros(d), bo: zeros(d),
  };
}

/**
 * Scaled dot-product self-attention over `heads` heads, PyTorch's
 * `MultiheadAttention` with the query, key and value all `x`: per head,
 * `softmax(Q Kᵀ / √dₕ) V`, the heads joined and projected by `Wo`. A padded
 * key gets the score −1e9, so its weight is exactly 0 and a real step attends
 * to the real steps only.
 */
function attend(p, x, heads, mask) {
  const [n, T, d] = x.shape;
  const dh = d / heads;
  const split = (v) => transpose(reshape(v, [n, T, heads, dh]), [0, 2, 1, 3]);
  const q = split(add(matmul(x, p.Wq), p.bq));
  const k = split(add(matmul(x, p.Wk), p.bk));
  const v = split(add(matmul(x, p.Wv), p.bv));
  let scores = mul(matmul(q, transpose(k, [0, 1, 3, 2])), 1 / Math.sqrt(dh));
  if (mask) scores = add(scores, reshape(mul(sub(1, mask), MASKED), [n, 1, 1, T]));
  const joined = reshape(transpose(matmul(activations.softmax(scores), v), [0, 2, 1, 3]), [n, T, d]);
  return add(matmul(joined, p.Wo), p.bo);
}

/** This layer's parameters under `prefix/`, without it. */
const under = (params, prefix) => Object.fromEntries(Object.entries(params)
  .filter(([k]) => k.startsWith(`${prefix}/`)).map(([k, v]) => [k.slice(prefix.length + 1), v]));

/** The layer {@link multiHeadAttention} makes. */
export class MultiHeadAttention extends Layer {
  constructor(heads, config = {}) {
    if (!Number.isInteger(heads) || heads < 1) throw new Error(`multiHeadAttention: needs a positive number of heads, got ${heads}`);
    super('multiHeadAttention', { heads, name: config.name });
  }
  outputShape([shape]) {
    const [, d] = sequenceOf(this.type, shape);
    headsOf(this.type, this.config.heads, d);
    return shape.slice();
  }
  build([shape], rng) {
    return attentionParams(shape[1], rng);
  }
  compute(params, [x], ctx) {
    return attend(params, x, this.config.heads, ctx.mask);
  }
}

/** The layer {@link transformerEncoder} makes. */
export class TransformerEncoder extends Layer {
  constructor(config = {}) {
    const { heads, ffDim, activation = 'relu', normFirst = false, dropout = 0, epsilon = 1e-5, name } = config;
    if (!Number.isInteger(heads) || heads < 1) throw new Error(`transformerEncoder: needs a positive number of heads, got ${heads}`);
    if (!Number.isInteger(ffDim) || ffDim < 1) throw new Error(`transformerEncoder: needs a positive ffDim, got ${ffDim}`);
    if (!(activation in activations)) throw new Error(`transformerEncoder: unknown activation "${activation}"; one of ${Object.keys(activations).join(', ')}`);
    if (!(dropout >= 0 && dropout < 1)) throw new Error(`transformerEncoder: dropout must be in [0, 1), got ${dropout}`);
    super('transformerEncoder', { heads, ffDim, activation, normFirst: Boolean(normFirst), dropout, epsilon, name });
  }
  outputShape([shape]) {
    const [, d] = sequenceOf(this.type, shape);
    headsOf(this.type, this.config.heads, d);
    return shape.slice();
  }
  build([shape], rng) {
    const d = shape[1];
    const f = this.config.ffDim;
    const params = {};
    for (const [k, v] of Object.entries(attentionParams(d, rng))) params[`attention/${k}`] = v;
    Object.assign(params, {
      'ff1/W': glorot(d, f, rng), 'ff1/b': zeros(f), 'ff2/W': glorot(f, d, rng), 'ff2/b': zeros(d),
      'norm1/gamma': { data: new Float64Array(d).fill(1), shape: [d] }, 'norm1/beta': zeros(d),
      'norm2/gamma': { data: new Float64Array(d).fill(1), shape: [d] }, 'norm2/beta': zeros(d),
    });
    return params;
  }
  stochastic([shape], name) {
    const p = this.config.dropout;
    if (p === 0) return null;
    const [T, d] = shape;
    return {
      [`${name}/drop1`]: { kind: 'dropout', p, shape: [T, d] },
      [`${name}/drop2`]: { kind: 'dropout', p, shape: [T, this.config.ffDim] },
      [`${name}/drop3`]: { kind: 'dropout', p, shape: [T, d] },
    };
  }
  compute(params, [x], ctx) {
    const { heads, activation, normFirst, dropout, epsilon } = this.config;
    const drop = (v, k) => (ctx.training && dropout > 0 ? mul(v, ctx.feed[`${ctx.name}/${k}`]) : v);
    const norm = new LayerNorm({ epsilon });
    const n1 = (v) => norm.compute(under(params, 'norm1'), [v]);
    const n2 = (v) => norm.compute(under(params, 'norm2'), [v]);
    const act = activation === 'relu' ? relu : activations[activation];
    const sa = (v) => drop(attend(under(params, 'attention'), v, heads, ctx.mask), 'drop1');
    const ff = (v) => {
      const hidden = drop(act(add(matmul(v, params['ff1/W']), params['ff1/b'])), 'drop2');
      return drop(add(matmul(hidden, params['ff2/W']), params['ff2/b']), 'drop3');
    };
    if (normFirst) {
      const h = add(x, sa(n1(x)));
      return add(h, ff(n2(h)));
    }
    const h = n1(add(x, sa(x)));
    return n2(add(h, ff(h)));
  }
}

/** The layer {@link positionalEncoding} makes. */
export class PositionalEncoding extends Layer {
  constructor(config = {}) {
    super('positionalEncoding', { name: config.name });
  }
  outputShape([shape]) {
    return sequenceOf(this.type, shape).slice();
  }
  compute(_p, [x]) {
    const [, T, d] = x.shape;
    const table = new Float64Array(T * d);
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < d; j++) {
        const angle = t / 10000 ** ((j - (j % 2)) / d);
        table[t * d + j] = j % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
      }
    }
    return add(x, { data: table, shape: [T, d] });
  }
}

/** The layer {@link globalPool} makes. */
export class GlobalPool extends Layer {
  constructor(config = {}) {
    const { mode = 'mean', name } = config;
    if (mode !== 'mean' && mode !== 'max') throw new Error(`globalPool: mode is "mean" or "max", got ${mode}`);
    super('globalPool', { mode, name });
  }
  outputShape([shape]) {
    return [sequenceOf(this.type, shape)[1]];
  }
  compute(_p, [x], ctx) {
    const { mask } = ctx;
    const [n, T] = x.shape;
    if (this.config.mode === 'mean') {
      if (!mask) return mean(x, { axis: 1 });
      // The sum over real steps divided by their count, as mean divides by the length.
      return div(sum(mul(x, reshape(mask, [n, T, 1])), { axis: 1 }), reshape(sum(mask, { axis: 1 }), [n, 1]));
    }
    if (!mask) return max(x, { axis: 1 });
    return max(add(x, reshape(mul(sub(1, mask), MASKED), [n, T, 1])), { axis: 1 });
  }
}

/**
 * Multi-head self-attention over a sequence `[T, d]`, returning `[T, d]`.
 * Every step is a mix of every real step, weighted by learned similarity:
 * PyTorch's `MultiheadAttention` with query, key and value all `x`. Padded
 * steps get no weight. `heads` must divide `d`. Parameters: `Wq`, `Wk`, `Wv`,
 * `Wo` `[d, d]`, Glorot uniform, and their biases, zero.
 * @param {number} heads
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').LayerFn}
 */
export const multiHeadAttention = (heads, config) => callable(new MultiHeadAttention(heads, config));
/**
 * A transformer encoder block over a sequence `[T, d]`, returning `[T, d]`.
 * PyTorch's `TransformerEncoderLayer`: self-attention and a two-layer
 * feed-forward network, each with a residual connection and layer
 * normalization, after it (`normFirst: false`, the original) or before it
 * (`normFirst: true`, steadier to train deep). `heads` must divide `d`;
 * padded steps are masked.
 * @param {Object} config
 * @param {number} config.heads - attention heads
 * @param {number} config.ffDim - the feed-forward width
 * @param {'linear'|'relu'|'tanh'|'sigmoid'|'softplus'|'elu'|'gelu'|'softmax'} [config.activation='relu'] -
 *   of the feed-forward network (`gelu` is PyTorch's `approximate='tanh'`)
 * @param {boolean} [config.normFirst=false]
 * @param {number} [config.dropout=0] - the rate at PyTorch's three places
 *   (after the attention, inside and after the feed-forward), in training
 * @param {number} [config.epsilon=1e-5] - of the layer normalizations
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const model = nn.sequential([
 *   nn.input([null, 8]),
 *   nn.positionalEncoding(),
 *   nn.transformerEncoder({ heads: 2, ffDim: 32, normFirst: true }),
 *   nn.globalPool(),
 *   nn.dense(1),
 * ]);
 */
export const transformerEncoder = (config) => callable(new TransformerEncoder(config));
/**
 * Sinusoidal positional encoding (Vaswani et al., 2017), added to a sequence
 * `[T, d]`: `sin(t / 10000^(2i/d))` on even features, `cos` on odd ones.
 * Attention is blind to order without it. No parameters; any length; shape
 * unchanged.
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').LayerFn}
 */
export const positionalEncoding = (config) => callable(new PositionalEncoding(config));
/**
 * A sequence `[T, d]` to one vector `[d]`: the mean, or the maximum, over the
 * real steps of each row, padding left out. What turns an encoder's
 * per-step output into one prediction per sequence.
 * @param {Object} [config]
 * @param {'mean'|'max'} [config.mode='mean']
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 */
export const globalPool = (config) => callable(new GlobalPool(config));
