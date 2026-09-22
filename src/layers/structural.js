import { add as gradAdd, concat as gradConcat, slice as gradSlice } from '@tangent.to/grad';
import { Layer, callable } from '../graph.js';

/** Join branches feature-wise: `[n, d1]`, `[n, d2]` become `[n, d1 + d2]`. */
export class Concat extends Layer {
  constructor(config = {}) {
    super('concat', { name: config.name });
  }
  outputShape(shapes) {
    if (shapes.length < 2) throw new Error('concat: needs at least two tensors');
    return [shapes.reduce((a, s) => a + s[0], 0)];
  }
  compute(_p, inputs) {
    return gradConcat(inputs, { axis: 1 });
  }
}

/** A contiguous run of features: `slice(x, start, size)` keeps columns `[start, start + size)`. */
export class Slice extends Layer {
  constructor(start, size, config = {}) {
    if (!Number.isInteger(start) || start < 0 || !Number.isInteger(size) || size < 1) {
      throw new Error('slice: start must be a non-negative integer and size a positive integer');
    }
    super('slice', { start, size, name: config.name });
  }
  outputShape([shape]) {
    const { start, size } = this.config;
    if (start + size > shape[0]) throw new Error(`slice: [${start}, ${start + size}) exceeds ${shape[0]} features`);
    return [size];
  }
  compute(_p, [x], ctx) {
    return gradSlice(x, [0, this.config.start], [ctx.n, this.config.size]);
  }
}

/** Elementwise sum of tensors of one shape: a residual connection. */
export class Add extends Layer {
  constructor(config = {}) {
    super('add', { name: config.name });
  }
  outputShape(shapes) {
    if (shapes.length < 2) throw new Error('add: needs at least two tensors');
    for (const s of shapes) if (s[0] !== shapes[0][0]) throw new Error('add: tensors must have the same shape');
    return shapes[0].slice();
  }
  compute(_p, inputs) {
    return gradAdd(...inputs);
  }
}

/**
 * The escape hatch: a function of the input Var, written in grad ops. It has
 * no parameters, and it reloads only where a function of its name is
 * registered with `registerLambda`, which `fromJSON` says plainly.
 */
export class Lambda extends Layer {
  constructor(fn, config = {}) {
    if (typeof fn !== 'function') throw new Error('lambda: expected a function of the input Var');
    const { outputShape, name } = config;
    super('lambda', { outputShape: outputShape ?? null, fnName: config.fnName ?? fn.name ?? null, name });
    this.fn = fn;
  }
  outputShape([shape]) {
    return this.config.outputShape ? this.config.outputShape.slice() : shape.slice();
  }
  compute(_p, [x], ctx) {
    return this.fn(x, ctx);
  }
}

export const concat = (tensors, config) => callable(new Concat(config))(...tensors);
export const slice = (tensor, start, size, config) => callable(new Slice(start, size, config))(tensor);
export const add = (tensors, config) => callable(new Add(config))(...tensors);
export const lambda = (fn, config) => callable(new Lambda(fn, config));
