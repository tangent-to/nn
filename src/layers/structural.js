import { add as gradAdd, concat as gradConcat, reshape as gradReshape, slice as gradSlice } from '@tangent.to/grad';
import { Layer, callable, shapeText } from '../graph.js';

/** Every axis but the last must agree, for the layers that work on features. */
function sameLeading(type, shapes) {
  const lead = (s) => JSON.stringify(s.slice(0, -1));
  for (const s of shapes) {
    if (s.length !== shapes[0].length || lead(s) !== lead(shapes[0])) {
      throw new Error(`${type}: tensors must agree on every axis but the last; got ${shapes.map(shapeText).join(' and ')}`);
    }
  }
}

/** Join branches feature-wise, on the last axis: `[n, d1]`, `[n, d2]` become `[n, d1 + d2]`. */
export class Concat extends Layer {
  constructor(config = {}) {
    super('concat', { name: config.name });
  }
  outputShape(shapes) {
    if (shapes.length < 2) throw new Error('concat: needs at least two tensors');
    sameLeading('concat', shapes);
    return [...shapes[0].slice(0, -1), shapes.reduce((a, s) => a + s[s.length - 1], 0)];
  }
  compute(_p, inputs) {
    return gradConcat(inputs, { axis: inputs[0].shape.length - 1 });
  }
}

/** A contiguous run of features: `slice(x, start, size)` keeps features `[start, start + size)` of the last axis. */
export class Slice extends Layer {
  constructor(start, size, config = {}) {
    if (!Number.isInteger(start) || start < 0 || !Number.isInteger(size) || size < 1) {
      throw new Error('slice: start must be a non-negative integer and size a positive integer');
    }
    super('slice', { start, size, name: config.name });
  }
  outputShape([shape]) {
    const { start, size } = this.config;
    const d = shape[shape.length - 1];
    if (start + size > d) throw new Error(`slice: [${start}, ${start + size}) exceeds ${d} features`);
    return [...shape.slice(0, -1), size];
  }
  compute(_p, [x]) {
    const begin = x.shape.map(() => 0);
    begin[begin.length - 1] = this.config.start;
    const size = x.shape.slice();
    size[size.length - 1] = this.config.size;
    return gradSlice(x, begin, size);
  }
}

/** Elementwise sum of tensors of one shape: a residual connection. */
export class Add extends Layer {
  constructor(config = {}) {
    super('add', { name: config.name });
  }
  outputShape(shapes) {
    if (shapes.length < 2) throw new Error('add: needs at least two tensors');
    for (const s of shapes) {
      if (JSON.stringify(s) !== JSON.stringify(shapes[0])) {
        throw new Error(`add: tensors must have the same shape; got ${shapes.map(shapeText).join(' and ')}`);
      }
    }
    return shapes[0].slice();
  }
  compute(_p, inputs) {
    return gradAdd(...inputs);
  }
}

/** The names functions were registered under with `registerLambda`. @private */
export const LAMBDA_NAMES = new WeakMap();

/** The layer {@link lambda} makes. */
export class Lambda extends Layer {
  constructor(fn, config = {}) {
    if (typeof fn !== 'function') throw new Error('lambda: expected a function of the input Var');
    const { outputShape, name } = config;
    super('lambda', { outputShape: outputShape ?? null, fnName: config.fnName ?? LAMBDA_NAMES.get(fn) ?? (fn.name || null), name });
    this.fn = fn;
  }
  outputShape([shape]) {
    return this.config.outputShape ? this.config.outputShape.slice() : shape.slice();
  }
  compute(_p, [x], ctx) {
    return this.fn(x, ctx);
  }
}

/**
 * Flatten a row to a vector: `[T, F]` becomes `[T·F]`, the steps one after
 * the other. Needs a fixed number of steps; a vector row passes unchanged.
 */
export class Flatten extends Layer {
  constructor(config = {}) {
    super('flatten', { name: config.name });
  }
  outputShape([shape]) {
    if (shape.some((d) => d === null)) {
      throw new Error(`flatten: needs a fixed number of steps, got ${shapeText(shape)}; declare the input as nn.input([steps, features]) with steps a number, or end with a recurrent layer instead`);
    }
    return [shape.reduce((a, b) => a * b, 1)];
  }
  compute(_p, [x]) {
    if (x.shape.length === 2) return x;
    return gradReshape(x, [x.shape[0], x.data.length / x.shape[0]]);
  }
}

/**
 * Join tensors feature-wise, on the last axis: `[d1]` and `[d2]` become
 * `[d1 + d2]` (`[T, d1]` and `[T, d2]` become `[T, d1 + d2]`). Takes the
 * tensors and returns the joined one, so it belongs in the functional API.
 * @param {import('../graph.js').Tensor[]} tensors - at least two, agreeing on every axis but the last
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').Tensor}
 * @example
 * const h = nn.concat([nn.dense(8)(x), nn.dense(4)(x)]);  // [12]
 */
export const concat = (tensors, config) => callable(new Concat(config))(...tensors);
/**
 * Features `[start, start + size)` of a tensor's last axis, as a tensor of
 * `size` features: a column or a block of columns out of the input.
 * @param {import('../graph.js').Tensor} tensor
 * @param {number} start - the first feature, from 0
 * @param {number} size - how many features
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').Tensor}
 */
export const slice = (tensor, start, size, config) => callable(new Slice(start, size, config))(tensor);
/**
 * Elementwise sum of tensors of one shape, a residual connection:
 * `nn.add([x, h])`. Takes the tensors and returns their sum.
 * @param {import('../graph.js').Tensor[]} tensors - at least two, of one shape
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').Tensor}
 */
export const add = (tensors, config) => callable(new Add(config))(...tensors);
/**
 * A layer from a function of the input Var, written in grad ops (`nn.grad`):
 * the escape hatch. It has no parameters. It reloads only where a function
 * of its name is registered with `registerLambda`, which `fromJSON` says
 * plainly. The name saved is the one the function was registered under,
 * else its own `name` (which a minifier may change): register it before
 * building the model.
 * @param {(x: import('@tangent.to/grad').Var, ctx: Object) => import('@tangent.to/grad').Var} fn -
 *   `x` is the batch, `[n, ...shape]`; `ctx` is as for `Layer.compute`
 * @param {Object} [config]
 * @param {Array<number|null>} [config.outputShape] - the output's feature
 *   shape, when it is not the input's
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const double = (v) => nn.grad.mul(v, 2);
 * nn.registerLambda('double', double);
 * const h = nn.lambda(double)(x);
 */
export const lambda = (fn, config) => callable(new Lambda(fn, config));
/**
 * Flatten a row to a vector: `[T, F]` becomes `[T·F]`, the steps one after
 * the other. Needs a fixed number of steps; a vector row passes unchanged.
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').LayerFn}
 */
export const flatten = (config) => callable(new Flatten(config));
