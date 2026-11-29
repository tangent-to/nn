import { concat, cos, matmul, maximum, minimum, mul, neg, sub } from '@tangent.to/grad';
import { createRng } from '@tangent.to/proba';
import { Layer, callable } from '../graph.js';

/**
 * `cos(2π v)` elementwise. The argument is first reduced by folds that keep
 * `cos(2π ·)`, each exact in floating point: `|v|`, then `min(a, 2P − a)` (a
 * reflection about `P`) for `P = 2⁵², …, 1, ½`, which leaves `a` in `[0, ½]`.
 * No rounding in the reduction, so it holds for any double (`2π v` itself
 * would lose `|v|·ε` of the angle), and the gradient, through the folds' ±1,
 * is `−2π sin(2π v)`.
 */
export function cos2pi(v) {
  // Above 2^53 every double is an even integer, where cos(2π v) = 1 as at 2^53.
  let a = minimum(maximum(v, neg(v)), 2 ** 53);
  for (let P = 2 ** 52; P >= 0.5; P /= 2) a = minimum(a, sub(2 * P, a));
  return cos(mul(a, 2 * Math.PI));
}

/** The layer {@link fourierFeatures} makes. */
export class FourierFeatures extends Layer {
  constructor(m, config = {}) {
    const { scale = 1, learnable = false, seed, name } = config;
    if (!Number.isInteger(m) || m < 1) throw new Error(`fourierFeatures: needs a positive number of frequencies, got ${m}`);
    if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`fourierFeatures: scale must be a positive number, got ${scale}`);
    if (seed !== undefined && seed !== null && !Number.isInteger(seed)) throw new Error(`fourierFeatures: seed must be an integer, got ${seed}`);
    super('fourierFeatures', { m, scale, learnable: Boolean(learnable), seed: seed ?? null, name });
  }
  outputShape([shape]) {
    return [...shape.slice(0, -1), 2 * this.config.m];
  }
  build([shape], rng) {
    const d = shape[shape.length - 1];
    const { m, scale, learnable, seed } = this.config;
    const draw = seed === null ? rng : createRng(seed);
    const B = new Float64Array(d * m);
    for (let i = 0; i < B.length; i++) B[i] = scale * draw.normal();
    return { B: learnable ? { data: B, shape: [d, m] } : { data: B, shape: [d, m], trainable: false } };
  }
  compute(params, [x]) {
    const u = matmul(x, params.B);
    // cos(2π (u − ¼)) = sin(2π u): both halves in one reduction.
    return cos2pi(concat([u, sub(u, 0.25)], { axis: u.shape.length - 1 }));
  }
}

/**
 * Random Fourier features (Tancik et al., 2020): `x` in `R^d` to
 * `[cos(2π x B), sin(2π x B)]`, `[2m]`, with `B` `[d, m]` drawn from
 * `N(0, scale²)`. A small network then fits functions of a few inputs with
 * detail at the scale `1 / scale`, which it misses on `x` itself. On the last
 * axis, so a sequence `[T, d]` gives `[T, 2m]`. `B` is saved with the model,
 * and fixed unless `learnable`.
 * @param {number} m - frequencies; the output has `2m` features
 * @param {Object} [config]
 * @param {number} [config.scale=1] - the standard deviation of `B`
 * @param {boolean} [config.learnable=false] - train `B`
 * @param {number} [config.seed] - draw `B` from this seed (the same `B` in
 *   every model) rather than from the model's generator
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const x = nn.input(2);
 * const h = nn.dense(64, { activation: 'relu' })(nn.fourierFeatures(32, { scale: 5 })(x));
 */
export const fourierFeatures = (m, config) => callable(new FourierFeatures(m, config));
