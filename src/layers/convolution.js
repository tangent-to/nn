import { add, concat, gather, matmul, max, mean, mul, reshape } from '@tangent.to/grad';
import { Layer, callable, shapeText } from '../graph.js';
import { activations } from './dense.js';

const positive = (v) => Number.isInteger(v) && v >= 1;

function sequenceOf(type, shape) {
  if (shape.length !== 2) {
    const hint = shape.length === 1 ? `; a spectrum of ${shape[0]} values is a sequence of ${shape[0]} steps of 1 feature: nn.input([${shape[0]}, 1])` : '';
    throw new Error(`${type}: expects a sequence [steps, features] per row, got ${shapeText(shape)}${hint}`);
  }
  return shape;
}

/**
 * Windows of a batch `[n, T, F]` as one gather: `[n, T', k, F]`, window `t`
 * the steps `t·stride + j·dilation`, `j < k`.
 */
function windows(x, k, stride, dilation, steps) {
  const [n, T, F] = x.shape;
  const index = new Float64Array(n * steps * k);
  let o = 0;
  for (let i = 0; i < n; i++) for (let t = 0; t < steps; t++) for (let j = 0; j < k; j++) index[o++] = i * T + t * stride + j * dilation;
  return gather(reshape(x, [n * T, F]), { data: index, shape: [n, steps, k] });
}

/** Output steps of a window of `span` steps moved by `stride` over `T`: PyTorch's floor rule. */
const stepsOut = (T, span, stride) => Math.floor((T - span) / stride) + 1;

/**
 * A 1D convolution over a sequence `[T, F]`, PyTorch's `Conv1d` (a
 * cross-correlation: output step `t`, filter `o` is
 * `b[o] + Σ_j Σ_c x[t·stride + j·dilation − left, c] · W[j, c, o]`), giving
 * `[T', filters]`.
 *
 * `padding: 'valid'` pads nothing: `T' = ⌊(T − dilation·(k − 1) − 1) / stride⌋ + 1`.
 * `'same'` pads `dilation·(k − 1)` zeros, the smaller half on the left
 * (PyTorch's split), so `T' = T`; like PyTorch it needs `stride` 1.
 *
 * Weights `W` `[kernelSize, F, filters]`, Keras's layout, `x · W` like
 * dense (PyTorch's `weight` is `W.permute(2, 1, 0)`), and bias `b`
 * `[filters]`. Initialized as dense is, Glorot uniform on fans `k·F` and
 * `k·filters` (He uniform with relu), zero biases.
 *
 * Sequences of unequal length (padded and masked) take `'same'`: padded
 * steps are zeroed before the convolution, so every real step sees what it
 * sees alone, and the output keeps the input's steps and mask. A convolution
 * that changes the number of steps needs every sequence at a fixed length.
 */
export class Conv1d extends Layer {
  constructor(filters, kernelSize, config = {}) {
    const { stride = 1, padding = 'valid', dilation = 1, activation = 'linear', useBias = true, init, name } = config;
    if (!positive(filters)) throw new Error(`conv1d: needs a positive number of filters, got ${filters}`);
    if (!positive(kernelSize)) throw new Error(`conv1d: needs a positive kernel size, got ${kernelSize}`);
    if (!positive(stride)) throw new Error(`conv1d: stride must be a positive integer, got ${stride}`);
    if (!positive(dilation)) throw new Error(`conv1d: dilation must be a positive integer, got ${dilation}`);
    if (padding !== 'valid' && padding !== 'same') throw new Error(`conv1d: padding is "valid" or "same", got ${padding}`);
    if (padding === 'same' && stride !== 1) throw new Error('conv1d: padding "same" needs stride 1, as in PyTorch');
    if (typeof activation === 'string' && !(activation in activations)) {
      throw new Error(`conv1d: unknown activation "${activation}"; one of ${Object.keys(activations).join(', ')}`);
    }
    const initName = init ?? (activation === 'relu' ? 'he' : 'glorot');
    if (initName !== 'he' && initName !== 'glorot') throw new Error(`conv1d: init is "glorot" or "he", got ${init}`);
    super('conv1d', { filters, kernelSize, stride, padding, dilation, activation, useBias, init: initName, name });
  }

  /** Steps of zeros before and after: PyTorch's 'same' split. */
  get pad() {
    const { padding, kernelSize, dilation } = this.config;
    if (padding === 'valid') return [0, 0];
    const total = dilation * (kernelSize - 1);
    return [Math.floor(total / 2), total - Math.floor(total / 2)];
  }

  outputShape([shape]) {
    const [T] = sequenceOf(this.type, shape);
    const { filters, kernelSize, stride, dilation, padding } = this.config;
    if (T === null) {
      if (padding === 'same') return [null, filters];
      throw new Error(`conv1d: padding "valid" changes the number of steps, which sequences of any length (${shapeText(shape)}) cannot carry their padding through; use padding "same", or a fixed number of steps`);
    }
    const [left, right] = this.pad;
    const span = dilation * (kernelSize - 1) + 1;
    if (T + left + right < span) throw new Error(`conv1d: a kernel spanning ${span} steps does not fit in ${T}`);
    return [stepsOut(T + left + right, span, stride), filters];
  }

  build([shape], rng) {
    const F = shape[1];
    const { filters, kernelSize: k, init, useBias } = this.config;
    const limit = init === 'he' ? Math.sqrt(6 / (k * F)) : Math.sqrt(6 / (k * (F + filters)));
    const W = new Float64Array(k * F * filters);
    for (let i = 0; i < W.length; i++) W[i] = (2 * rng.float() - 1) * limit;
    const params = { W: { data: W, shape: [k, F, filters] } };
    if (useBias) params.b = { data: new Float64Array(filters), shape: [filters] };
    return params;
  }

  compute(params, [x], ctx) {
    const { filters, kernelSize: k, stride, dilation, padding, activation, useBias } = this.config;
    let [n, T, F] = x.shape;
    if (ctx.mask) {
      if (padding !== 'same') throw new Error(`${ctx.name} (${this.type}): sequences shorter than the model's ${T} steps are padded; padding "valid" would mix the padding into the steps it keeps. Give every sequence ${T} steps, or use padding "same"`);
      x = mul(x, reshape(ctx.mask, [n, T, 1]));
    }
    const [left, right] = this.pad;
    if (left + right > 0) {
      const zeros = (s) => ({ data: new Float64Array(n * s * F), shape: [n, s, F] });
      x = concat([...(left ? [zeros(left)] : []), x, ...(right ? [zeros(right)] : [])], { axis: 1 });
      T += left + right;
    }
    const steps = stepsOut(T, dilation * (k - 1) + 1, stride);
    const cols = reshape(windows(x, k, stride, dilation, steps), [n, steps, k * F]);
    const z = matmul(cols, reshape(params.W, [k * F, filters]));
    const act = typeof activation === 'function' ? activation : activations[activation];
    return act(useBias ? add(z, params.b) : z);
  }
}

/**
 * Max or average pooling over the steps of a sequence `[T, F]`, PyTorch's
 * `MaxPool1d` and `AvgPool1d` without padding, floor mode: windows of `size`
 * steps every `stride` (`size` by default), each feature on its own, giving
 * `[⌊(T − size) / stride⌋ + 1, F]`. Needs every sequence at a fixed length.
 */
export class Pool1d extends Layer {
  constructor(mode, size, config = {}) {
    if (mode !== 'max' && mode !== 'avg') throw new Error(`pool1d: mode is "max" or "avg", got ${mode}`);
    const type = `${mode}Pool1d`;
    const { stride = size, name } = config;
    if (!positive(size)) throw new Error(`${type}: needs a positive window size, got ${size}`);
    if (!positive(stride)) throw new Error(`${type}: stride must be a positive integer, got ${stride}`);
    super(type, { size, stride, name });
    this.mode = mode;
  }
  outputShape([shape]) {
    const [T, F] = sequenceOf(this.type, shape);
    if (T === null) throw new Error(`${this.type}: pooling changes the number of steps, which sequences of any length (${shapeText(shape)}) cannot carry their padding through; use a fixed number of steps, or nn.globalPool()`);
    if (T < this.config.size) throw new Error(`${this.type}: a window of ${this.config.size} steps does not fit in ${T}`);
    return [stepsOut(T, this.config.size, this.config.stride), F];
  }
  compute(_p, [x], ctx) {
    const { size, stride } = this.config;
    if (ctx.mask) throw new Error(`${ctx.name} (${this.type}): sequences shorter than the model's ${x.shape[1]} steps are padded, and pooling would mix the padding in; give every sequence ${x.shape[1]} steps`);
    const w = windows(x, size, stride, 1, stepsOut(x.shape[1], size, stride));
    return this.mode === 'max' ? max(w, { axis: 2 }) : mean(w, { axis: 2 });
  }
}

/**
 * A 1D convolution over the steps of a sequence `[T, F]`, PyTorch's `Conv1d`
 * (a cross-correlation), giving `[T', filters]`. `padding: 'valid'` pads
 * nothing, `T' = ⌊(T − dilation·(kernelSize − 1) − 1) / stride⌋ + 1`;
 * `'same'` pads zeros, the smaller half on the left (PyTorch's split), so
 * `T' = T`, and needs `stride` 1. Sequences of unequal length (padded and
 * masked) take `'same'` only.
 *
 * Weights `W` `[kernelSize, F, filters]`, Keras's layout (PyTorch's `weight`
 * is `W.permute(2, 1, 0)`), and bias `b` `[filters]`. Glorot uniform on fans
 * `kernelSize·F` and `kernelSize·filters` (He uniform with relu), zero biases.
 * A spectrum of 200 values per row is the sequence `nn.input([200, 1])`.
 * @param {number} filters - output features per step
 * @param {number} kernelSize - steps per window
 * @param {Object} [config]
 * @param {number} [config.stride=1]
 * @param {'valid'|'same'} [config.padding='valid']
 * @param {number} [config.dilation=1] - steps between a window's taps
 * @param {'linear'|'relu'|'tanh'|'sigmoid'|'softplus'|'elu'|'gelu'|'softmax'|((z: import('@tangent.to/grad').Var) => import('@tangent.to/grad').Var)} [config.activation='linear'] -
 *   a name, or a function of the Var, registered with `registerLambda` to
 *   save, as for `dense`
 * @param {boolean} [config.useBias=true]
 * @param {'glorot'|'he'} [config.init] - `'he'` with relu, `'glorot'` otherwise
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const x = nn.input([200, 1]);
 * const h = nn.conv1d(8, 7, { activation: 'relu' })(x);   // [194, 8]
 * const out = nn.dense(1)(nn.globalPool()(nn.maxPool1d(2)(h)));
 */
export const conv1d = (filters, kernelSize, config) => callable(new Conv1d(filters, kernelSize, config));
/**
 * Max pooling over the steps of a sequence `[T, F]`, PyTorch's `MaxPool1d`
 * without padding: the maximum of windows of `size` steps every `stride`,
 * each feature on its own, giving `[⌊(T − size) / stride⌋ + 1, F]`. Needs
 * every sequence at a fixed length.
 * @param {number} size - steps per window
 * @param {Object} [config]
 * @param {number} [config.stride=size]
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 */
export const maxPool1d = (size, config) => callable(new Pool1d('max', size, config));
/**
 * Average pooling over the steps of a sequence `[T, F]`, PyTorch's
 * `AvgPool1d` without padding: the mean of windows of `size` steps every
 * `stride`, each feature on its own, giving `[⌊(T − size) / stride⌋ + 1, F]`.
 * Needs every sequence at a fixed length.
 * @param {number} size - steps per window
 * @param {Object} [config]
 * @param {number} [config.stride=size]
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 */
export const avgPool1d = (size, config) => callable(new Pool1d('avg', size, config));
