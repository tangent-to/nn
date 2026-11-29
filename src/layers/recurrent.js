import { add, concat, gather, matmul, mul, reshape, sigmoid, slice, sub, tanh } from '@tangent.to/grad';
import { Layer, callable, layerOf, shapeText } from '../graph.js';

/** Gate blocks per cell, in PyTorch's order: GRU r, z, n; LSTM i, f, g, o. */
const GATES = { gru: 3, lstm: 4 };

/** An `H × H` orthogonal matrix, row-major: Gram–Schmidt on normal draws. */
function orthogonal(H, rng) {
  const q = new Float64Array(H * H);
  for (let i = 0; i < H; i++) {
    for (;;) {
      for (let j = 0; j < H; j++) q[i * H + j] = rng.normal();
      for (let k = 0; k < i; k++) {
        let dot = 0;
        for (let j = 0; j < H; j++) dot += q[i * H + j] * q[k * H + j];
        for (let j = 0; j < H; j++) q[i * H + j] -= dot * q[k * H + j];
      }
      let norm = 0;
      for (let j = 0; j < H; j++) norm += q[i * H + j] ** 2;
      norm = Math.sqrt(norm);
      if (norm > 1e-8) {
        for (let j = 0; j < H; j++) q[i * H + j] /= norm;
        break;
      }
    }
  }
  return q;
}

/**
 * A recurrent layer over a sequence `[T, F]`: a GRU or an LSTM, PyTorch's
 * equations and gate order, from a zero state.
 *
 *   GRU   r, z = sigmoid(x W + bW + h U + bU), for their column blocks
 *         n    = tanh(x W_n + bW_n + r · (h U_n + bU_n))
 *         h'   = (1 − z) · n + z · h
 *   LSTM  i, f, g, o = blocks of x W + h U + b
 *         c'   = sigmoid(f) · c + sigmoid(i) · tanh(g),   h' = sigmoid(o) · tanh(c')
 *
 * Parameters, for `F` input features and `H` units: `W` `[F, G·H]`, `U`
 * `[H, G·H]`, and the biases, `bW` and `bU` `[3H]` for the GRU (PyTorch's
 * two, which the reset gate keeps apart), `b` `[4H]` for the LSTM (its two
 * only ever appear summed). Glorot-uniform `W`, orthogonal blocks of `U`,
 * zero biases but the LSTM's forget gate, which starts at 1.
 *
 * Padding: where the batch's mask is 0 the step is skipped, `h` (and `c`)
 * carried unchanged, so a sequence padded inside a batch ends where it would
 * alone. With `returnSequences` the output is every step's `h`, `[T, H]`
 * (a padded step repeats the last real one); without, the last `h`, `[H]`.
 */
export class Recurrent extends Layer {
  constructor(cell, units, config = {}) {
    if (!(cell in GATES)) throw new Error(`recurrent: unknown cell "${cell}"; one of ${Object.keys(GATES).join(', ')}`);
    if (!Number.isInteger(units) || units < 1) throw new Error(`${cell}: needs a positive unit count, got ${units}`);
    const { returnSequences = false, name } = config;
    super(cell, { units, returnSequences: Boolean(returnSequences), name });
  }

  outputShape([shape]) {
    if (shape.length !== 2) {
      throw new Error(`${this.type}: expects a sequence [steps, features] per row, got ${shapeText(shape)}; declare the input with nn.input([steps, features])`);
    }
    const H = this.config.units;
    return this.config.returnSequences ? [shape[0], H] : [H];
  }

  build([shape], rng) {
    const F = shape[1];
    const H = this.config.units;
    const G = GATES[this.type];
    const limit = Math.sqrt(6 / (F + G * H));
    const W = new Float64Array(F * G * H);
    for (let i = 0; i < W.length; i++) W[i] = (2 * rng.float() - 1) * limit;
    // U is [H, G·H]: an orthogonal H × H block per gate, side by side.
    const U = new Float64Array(H * G * H);
    for (let g = 0; g < G; g++) {
      const q = orthogonal(H, rng);
      for (let i = 0; i < H; i++) for (let j = 0; j < H; j++) U[i * G * H + g * H + j] = q[i * H + j];
    }
    const params = { W: { data: W, shape: [F, G * H] }, U: { data: U, shape: [H, G * H] } };
    if (this.type === 'gru') {
      params.bW = { data: new Float64Array(G * H), shape: [G * H] };
      params.bU = { data: new Float64Array(G * H), shape: [G * H] };
    } else {
      const b = new Float64Array(G * H);
      b.fill(1, H, 2 * H);
      params.b = { data: b, shape: [G * H] };
    }
    return params;
  }

  compute(params, [x], ctx) {
    const [n, T] = x.shape;
    const H = this.config.units;
    const G = GATES[this.type];
    const gru = this.type === 'gru';
    // The input projection of every step in one batched product.
    const xw = add(matmul(x, params.W), gru ? params.bW : params.b);
    const step = (t) => reshape(slice(xw, [0, t, 0], [n, 1, G * H]), [n, G * H]);
    const cols = (v, k, m = 1) => slice(v, [0, k * H], [n, m * H]);
    const { mask } = ctx;
    const keepOld = mask ? sub(1, mask) : null;
    // The state's bias terms at t = 0, where h U is zero.
    const bU = gru ? { rz: slice(params.bU, [0], [2 * H]), n: slice(params.bU, [2 * H], [H]) } : null;

    let h = null;
    let c = null;
    const outs = [];
    for (let t = 0; t < T; t++) {
      const a = step(t);
      let hNew;
      let cNew = null;
      if (gru) {
        const hu = h === null ? null : add(matmul(h, params.U), params.bU);
        const rz = sigmoid(add(cols(a, 0, 2), hu === null ? bU.rz : cols(hu, 0, 2)));
        const r = slice(rz, [0, 0], [n, H]);
        const z = slice(rz, [0, H], [n, H]);
        const cand = tanh(add(cols(a, 2), mul(r, hu === null ? bU.n : cols(hu, 2))));
        // (1 − z) · n + z · h, with h = 0 at the first step.
        hNew = h === null ? mul(sub(1, z), cand) : add(mul(sub(1, z), cand), mul(z, h));
      } else {
        const g = h === null ? a : add(a, matmul(h, params.U));
        const i = sigmoid(cols(g, 0));
        const f = sigmoid(cols(g, 1));
        const cand = tanh(cols(g, 2));
        const o = sigmoid(cols(g, 3));
        cNew = c === null ? mul(i, cand) : add(mul(f, c), mul(i, cand));
        hNew = mul(o, tanh(cNew));
      }
      if (mask) {
        // m · new + (1 − m) · old: a real step (m = 1) is exactly the new state.
        const m = slice(mask, [0, t], [n, 1]);
        const k = slice(keepOld, [0, t], [n, 1]);
        h = h === null ? mul(m, hNew) : add(mul(m, hNew), mul(k, h));
        if (!gru) c = c === null ? mul(m, cNew) : add(mul(m, cNew), mul(k, c));
      } else {
        h = hNew;
        c = cNew;
      }
      if (this.config.returnSequences) outs.push(reshape(h, [n, 1, H]));
    }
    if (!this.config.returnSequences) return h;
    return outs.length === 1 ? outs[0] : concat(outs, { axis: 1 });
  }
}

/**
 * A GRU layer over a sequence `[T, F]`: the last state `[units]`, or with
 * `returnSequences` every step's, `[T, units]`. PyTorch's equations and gate
 * order (r, z, n) from a zero state, Keras's initialization. Padded steps are
 * skipped, so a sequence ends where it would alone.
 * @param {number} units - the state's size
 * @param {Object} [config]
 * @param {boolean} [config.returnSequences=false] - every step's state, to
 *   stack another recurrent layer or predict per step
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const x = nn.input([null, 3]);
 * const h = nn.gru(32, { returnSequences: true })(x);   // [T, 32]
 * const out = nn.dense(1)(nn.gru(16)(h));                // [1]
 */
export const gru = (units, config) => callable(new Recurrent('gru', units, config));
/**
 * An LSTM layer over a sequence `[T, F]`: the last state `h` `[units]`, or
 * with `returnSequences` every step's, `[T, units]`. PyTorch's equations and
 * gate order (i, f, g, o) from a zero state, Keras's initialization
 * (forget-gate bias 1). Padded steps are skipped, so a sequence ends where it
 * would alone.
 * @param {number} units - the state's size
 * @param {Object} [config]
 * @param {boolean} [config.returnSequences=false]
 * @param {string} [config.name]
 * @returns {import('../graph.js').LayerFn}
 */
export const lstm = (units, config) => callable(new Recurrent('lstm', units, config));

/**
 * Both directions of a recurrent layer: `nn.bidirectional(nn.gru(H))`. One
 * copy of the layer reads each sequence forward, another, with its own
 * weights, reads it backward, each sequence reversed within its own length so
 * padding stays at the end. Their outputs are joined on the last axis: `[2H]`,
 * the forward state at the last step beside the backward one at the first
 * (PyTorch's `h_n` of a bidirectional layer), or with `returnSequences`
 * `[T, 2H]`, the backward outputs put back in time order.
 *
 * The reversal is a gather with a per-row index of steps the batch carries
 * (`nn/reverse`), which `inputFeed` adds for a model that has this layer.
 */
export class Bidirectional extends Layer {
  constructor(wrapped, config = {}) {
    const inner = layerOf(wrapped);
    if (!(inner instanceof Recurrent)) throw new Error('bidirectional: wraps a recurrent layer, nn.gru or nn.lstm');
    super('bidirectional', { name: config.name });
    this.inner = inner;
  }
  outputShape(shapes) {
    const out = this.inner.outputShape(shapes);
    return [...out.slice(0, -1), 2 * out[out.length - 1]];
  }
  build(shapes, rng) {
    const params = {};
    for (const direction of ['forward', 'backward']) {
      for (const [k, v] of Object.entries(this.inner.build(shapes, rng))) params[`${direction}/${k}`] = v;
    }
    return params;
  }
  compute(params, [x], ctx) {
    const own = (direction) => Object.fromEntries(Object.entries(params)
      .filter(([k]) => k.startsWith(`${direction}/`)).map(([k, v]) => [k.slice(direction.length + 1), v]));
    const fw = this.inner.compute(own('forward'), [x], ctx);
    const bw = this.inner.compute(own('backward'), [reverse(x, ctx)], ctx);
    const back = this.inner.config.returnSequences ? reverse(bw, ctx) : bw;
    return concat([fw, back], { axis: fw.shape.length - 1 });
  }
}

/** Each row of `v` (`[n, T, d]`) reversed within its real steps; its own inverse. */
function reverse(v, ctx) {
  const steps = ctx.feed['nn/reverse'];
  if (!steps) throw new Error('bidirectional: the batch has no reversal index; it is built by model.inputFeed');
  const [n, T, d] = v.shape;
  // Row i's steps sit at i·T … i·T + T − 1 of the flattened batch.
  const offsets = { data: Float64Array.from({ length: n }, (_, i) => i * T), shape: [n, 1] };
  return gather(reshape(v, [n * T, d]), add(steps, offsets));
}

/**
 * Both directions of a recurrent layer, `nn.bidirectional(nn.gru(units))`:
 * `[2·units]`, or with the wrapped layer's `returnSequences` `[T, 2·units]`.
 * PyTorch's bidirectional layer: a copy of the layer reads each sequence
 * forward, another, with its own weights, reads it backward (within its own
 * length, so padding stays at the end), and their outputs are joined, the
 * forward state at the last step beside the backward one at the first, or
 * every step's in time order.
 * @param {import('../graph.js').LayerFn|import('../graph.js').Layer} wrapped - `nn.gru(units, config)` or `nn.lstm(units, config)`
 * @param {{ name?: string }} [config]
 * @returns {import('../graph.js').LayerFn}
 * @example
 * const h = nn.bidirectional(nn.lstm(16))(x);   // [32]
 */
export const bidirectional = (wrapped, config) => callable(new Bidirectional(wrapped, config));
