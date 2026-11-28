/**
 * Custom code for the runtime check: a layer with parameters, a lambda and a
 * loss, registered under names. The calling thread calls `register(nn, grad)`
 * and so does a setup module in every worker (setup-node.mjs here; the
 * browser harness writes one that imports nn from its CDN URL), each with its
 * own nn and grad, as an application would.
 */
export function register(nn, grad) {
  const { mul, square, sub } = grad;
  /** A learned scale per feature. */
  class Scale extends nn.Layer {
    constructor(config = {}) {
      super('scale', { init: config.init ?? 1, name: config.name });
    }
    outputShape([shape]) {
      return shape.slice();
    }
    build([shape]) {
      const d = shape[shape.length - 1];
      return { s: { data: new Float64Array(d).fill(this.config.init), shape: [d] } };
    }
    compute(params, [x]) {
      return mul(x, params.s);
    }
  }
  nn.registerLayer('scale', (config) => new Scale(config));
  const double = (v) => mul(v, 2);
  nn.registerLambda('double', double);
  nn.registerLoss('quartic', (p, t, w) => nn.losses.weightedMean(square(square(sub(p, t))), w));
  return { Scale, double };
}
