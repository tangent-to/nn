import { add, div, exp, log, matmul, max, minimum, mul, relu, sigmoid, sub, sum, tanh } from '@tangent.to/grad';
import { Layer, callable } from '../graph.js';

/**
 * The activations layers take by name (`dense`, `conv1d`,
 * `transformerEncoder`), as functions of a grad `Var`. `relu`, `tanh` and
 * `sigmoid` are grad kernels; the rest are written in them and cost a few
 * nodes each. `gelu` is the tanh approximation; `softmax` is on the last axis.
 * @type {Record<'linear'|'relu'|'tanh'|'sigmoid'|'softplus'|'elu'|'gelu'|'softmax', (x: import('@tangent.to/grad').Var) => import('@tangent.to/grad').Var>}
 */
export const activations = {
  linear: (x) => x,
  relu,
  tanh,
  sigmoid,
  softplus: (x) => log(add(1, exp(x))),
  // relu(x) + (exp(min(x, 0)) - 1) clipped at 0: the negative arm of elu.
  elu: (x) => add(relu(x), minimum(sub(exp(minimum(x, 0)), 1), 0)),
  // The tanh approximation, as PyTorch's 'tanh' gelu.
  gelu: (x) => mul(0.5, x, add(1, tanh(mul(0.7978845608028654, add(x, mul(0.044715, mul(x, x, x))))))),
  // On the last axis, shifted by its maximum so no exponential overflows.
  softmax: (x) => {
    const axis = x.shape.length - 1;
    const e = exp(sub(x, max(x, { axis, keepDims: true })));
    return div(e, sum(e, { axis, keepDims: true }));
  },
};

/** The layer {@link dense} makes. */
export class Dense extends Layer {
  constructor(units, config = {}) {
    const { activation = 'linear', useBias = true, init, name } = config;
    if (!Number.isInteger(units) || units < 1) throw new Error(`dense: needs a positive unit count, got ${units}`);
    if (typeof activation === 'string' && !(activation in activations)) {
      throw new Error(`dense: unknown activation "${activation}"; one of ${Object.keys(activations).join(', ')}`);
    }
    super('dense', { units, activation, useBias, init: init ?? (activation === 'relu' ? 'he' : 'glorot'), name });
  }

  outputShape([shape]) {
    return [...shape.slice(0, -1), this.config.units];
  }

  build([shape], rng) {
    const dIn = shape[shape.length - 1];
    const dOut = this.config.units;
    const limit = this.config.init === 'he' ? Math.sqrt(6 / dIn) : Math.sqrt(6 / (dIn + dOut));
    const W = new Float64Array(dIn * dOut);
    for (let i = 0; i < W.length; i++) W[i] = (2 * rng.float() - 1) * limit;
    const params = { W: { data: W, shape: [dIn, dOut] } };
    if (this.config.useBias) params.b = { data: new Float64Array(dOut), shape: [dOut] };
    return params;
  }

  compute(params, [x]) {
    const act = typeof this.config.activation === 'function' ? this.config.activation : activations[this.config.activation];
    const z = this.config.useBias ? add(matmul(x, params.W), params.b) : matmul(x, params.W);
    return act(z);
  }
}

/**
 * A fully connected layer: `activation(x · W + b)`, on the last axis, `[F]` to
 * `[units]`. On a sequence `[T, F]` the same weights apply at every step,
 * giving `[T, units]`.
 *
 * Weights `W` `[F, units]`, Glorot uniform by default, He uniform when the
 * activation is relu (where Glorot halves the signal at every layer); biases
 * `b` `[units]`, zero.
 *
 * @param {number} units - output features
 * @param {Object} [config]
 * @param {'linear'|'relu'|'tanh'|'sigmoid'|'softplus'|'elu'|'gelu'|'softmax'|((z: import('@tangent.to/grad').Var) => import('@tangent.to/grad').Var)} [config.activation='linear'] -
 *   a name from `activations`, or a function of the Var in grad ops; a model
 *   with one saves (and trains in workers) once it is registered with
 *   `registerLambda`
 * @param {boolean} [config.useBias=true]
 * @param {'glorot'|'he'} [config.init] - `'he'` with relu, `'glorot'` otherwise
 * @param {string} [config.name] - the layer's name in `summary` and the saved
 *   model; `dense_1`, `dense_2`, … by default
 * @returns {import('../graph.js').LayerFn} the layer: call it on a tensor
 * @example
 * const x = nn.input(4);
 * const h = nn.dense(16, { activation: 'relu' })(x);  // [16]
 * const model = nn.model(x, nn.dense(1)(h));
 */
export const dense = (units, config) => callable(new Dense(units, config));
