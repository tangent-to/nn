import { add, div, gather, mean, mul, reshape, sqrt, square, sub } from '@tangent.to/grad';
import { Layer, callable, shapeText } from '../graph.js';

/** The layer {@link layerNorm} makes. */
export class LayerNorm extends Layer {
  constructor(config = {}) {
    const { epsilon = 1e-5, name } = config;
    if (!(epsilon > 0)) throw new Error(`layerNorm: epsilon must be positive, got ${epsilon}`);
    super('layerNorm', { epsilon, name });
  }
  outputShape([shape]) {
    return shape.slice();
  }
  build([shape]) {
    const d = shape[shape.length - 1];
    return {
      gamma: { data: new Float64Array(d).fill(1), shape: [d] },
      beta: { data: new Float64Array(d), shape: [d] },
    };
  }
  compute(params, [x]) {
    const axis = x.shape.length - 1;
    const centred = sub(x, mean(x, { axis, keepDims: true }));
    const spread = sqrt(add(mean(square(centred), { axis, keepDims: true }), this.config.epsilon));
    return add(mul(div(centred, spread), params.gamma), params.beta);
  }
}

/** The layer {@link embedding} makes. */
export class Embedding extends Layer {
  constructor(vocabulary, dim, config = {}) {
    if (!Number.isInteger(vocabulary) || vocabulary < 1) throw new Error(`embedding: needs a positive vocabulary size, got ${vocabulary}`);
    if (!Number.isInteger(dim) || dim < 1) throw new Error(`embedding: needs a positive dimension, got ${dim}`);
    super('embedding', { vocabulary, dim, name: config.name });
  }
  outputShape([shape]) {
    if (shape[shape.length - 1] !== 1) {
      throw new Error(`embedding: takes one code per row or per step, a last axis of 1; got ${shapeText(shape)}. Slice the categorical column out with nn.slice(x, column, 1) first`);
    }
    return [...shape.slice(0, -1), this.config.dim];
  }
  build(_shapes, rng) {
    const { vocabulary, dim } = this.config;
    const table = new Float64Array(vocabulary * dim);
    for (let i = 0; i < table.length; i++) table[i] = (2 * rng.float() - 1) * 0.05;
    return { table: { data: table, shape: [vocabulary, dim] } };
  }
  compute(params, [x]) {
    // Drop the axis of one code; gather puts the vector where it was.
    return gather(params.table, reshape(x, x.shape.slice(0, -1)));
  }
}

/**
 * Layer normalization (Ba, Kiros and Hinton, 2016) on the last axis:
 * `(x − mean) / sqrt(var + ε) · γ + β`, with the variance the biased one, as
 * PyTorch's `layer_norm`. On a sequence it normalizes every step on its own.
 * `γ` starts at 1 and `β` at 0. Shape unchanged.
 * @param {Object} [config]
 * @param {number} [config.epsilon=1e-5]
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 */
export const layerNorm = (config) => callable(new LayerNorm(config));
/**
 * An embedding: integer codes `0 … vocabulary − 1` to learned vectors of
 * `dim` values. Takes a feature axis of one code, `[1]` or a sequence
 * `[T, 1]`, and returns `[dim]` or `[T, dim]`: a categorical column of a
 * table (sliced out with `nn.slice`), or a sequence of tokens. A code that is
 * not an integer in range is refused on the forward pass. Weights `table`
 * `[vocabulary, dim]` start uniform on ±0.05, as Keras's.
 * @param {number} vocabulary - how many codes
 * @param {number} dim - values per vector
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const x = nn.input(3);                                    // column 0 holds a code 0 … 9
 * const e = nn.embedding(10, 4)(nn.slice(x, 0, 1));         // [4]
 * const h = nn.concat([e, nn.slice(x, 1, 2)]);              // [6]
 */
export const embedding = (vocabulary, dim, config) => callable(new Embedding(vocabulary, dim, config));
