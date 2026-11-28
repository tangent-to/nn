import { add, div, log, matmul, mul, sigmoid, sub, sum, square } from '@tangent.to/grad';
import { Layer, callable, layerOf } from '../graph.js';

/**
 * Dropout: in training, multiply by a mask the loop drew, `Bernoulli(1 - p) /
 * (1 - p)` so the expectation is kept; at `predict` the identity; at
 * `predict({ samples })` the loop draws again.
 */
export class Dropout extends Layer {
  constructor(rate, config = {}) {
    if (!(rate >= 0 && rate < 1)) throw new Error(`dropout: rate must be in [0, 1), got ${rate}`);
    super('dropout', { rate, name: config.name });
  }
  outputShape([shape]) {
    return shape.slice();
  }
  stochastic([shape], name) {
    return { [`${name}/mask`]: { kind: 'dropout', p: this.config.rate, shape } };
  }
  compute(_p, [x], ctx) {
    if (!ctx.training || this.config.rate === 0) return x;
    return mul(x, ctx.feed[`${ctx.name}/mask`]);
  }
}

/**
 * Concrete dropout (Gal, Hron and Kendall, 2017): the rate is learned. Wraps
 * the dense layer it feeds, because its weight regularizer is written on that
 * layer's `W`.
 *
 * The drop mask is the relaxed Bernoulli `z = sigmoid((logit p + logit u) / t)`
 * with `u ~ Uniform(0, 1)` drawn by the loop and `p = sigmoid(logitP)` the
 * layer's one parameter (one per input feature with `perFeature`). The
 * dropped input is `x · (1 - z) / (1 - p)`, its expectation `x`. Two terms join the objective, with
 * coefficients the loop computes from the training-set size `N` and hands
 * over in the feed (5.4 of the design note):
 *
 *   weightReg · ||W||² / (1 - p)
 *   dropReg · K · (p log p + (1 - p) log(1 - p))    K = input width
 */
export class ConcreteDropout extends Layer {
  constructor(wrapped, config = {}) {
    const inner = layerOf(wrapped);
    if (inner.type !== 'dense') throw new Error('concreteDropout: wraps a dense layer');
    const { temperature = 0.1, initRate = 0.1, perFeature = false, priorLengthScale = 1e-2, name } = config;
    super('concreteDropout', { temperature, initRate, perFeature, priorLengthScale, name });
    this.inner = inner;
  }
  outputShape(shapes) {
    return this.inner.outputShape(shapes);
  }
  build([shape], rng) {
    const dense = this.inner.build([shape], rng);
    // One rate is a scalar, so it broadcasts against the [n, d] mask; per
    // feature it is a vector over the columns, which broadcasts over rows.
    const p0 = this.config.initRate;
    const logit0 = Math.log(p0 / (1 - p0));
    const d = shape[shape.length - 1];
    const logitP = this.config.perFeature
      ? { data: new Float64Array(d).fill(logit0), shape: [d] }
      : { data: Float64Array.of(logit0), shape: [] };
    return { ...dense, logitP };
  }
  stochastic([shape], name) {
    return { [`${name}/u`]: { kind: 'uniform', shape } };
  }
  compute(params, [x], ctx) {
    let h = x;
    if (ctx.training) {
      const p = sigmoid(params.logitP);
      const u = ctx.feed[`${ctx.name}/u`];
      const logitU = sub(log(u), log(sub(1, u)));
      // The relaxed Bernoulli is the probability of DROPPING; the mask keeps.
      const drop = sigmoid(div(add(params.logitP, logitU), this.config.temperature));
      h = div(mul(x, sub(1, drop)), sub(1, p));
    }
    return this.inner.compute(params, [h], ctx);
  }
  regularizer(params, feed) {
    // Coefficients l² / (τN) and 2 / (τN), the reference implementation's,
    // with 1 / (τN) arriving in the feed so a refit on another N is right.
    const p = sigmoid(params.logitP);
    const K = params.W.shape[0];
    // ||W_i||² per input feature i, so the per-feature form divides each row
    // by its own 1 - p_i; with one rate the sum is the same as ||W||² / (1 - p).
    const rowSq = matmul(square(params.W), new Array(params.W.shape[1]).fill(1));
    const l2 = this.config.priorLengthScale ** 2;
    const wTerm = mul(l2, feed['nn/invTauN'], sum(div(rowSq, sub(1, p))));
    const ent = add(mul(p, log(p)), mul(sub(1, p), log(sub(1, p))));
    const dTerm = mul(2, feed['nn/invTauN'], this.config.perFeature ? sum(ent) : mul(K, sum(ent)));
    return add(wTerm, dTerm);
  }
  /** The learned rate(s), for `summary` and inspection. */
  rate(params) {
    return Array.from(params.logitP.data, (v) => 1 / (1 + Math.exp(-v)));
  }
}

export const dropout = (rate, config) => callable(new Dropout(rate, config));
export const concreteDropout = (wrapped, config) => callable(new ConcreteDropout(wrapped, config));
