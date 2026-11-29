/**
 * The symbolic graph: tensors that remember which layer produced them from
 * what, and layers that own their configuration.
 *
 * Nothing here computes. A `Tensor` is a promise of a batch of rows with
 * `shape` features each; a `Layer` knows how to make one from others, and how
 * to compute it on grad `Var`s when `model` asks. Parameters do not live on
 * the layer: `build` returns fresh ones and the model owns them, so that two
 * models traced through the same layers (a clone, an ensemble member) do not
 * share weights, while one layer applied twice inside one model does.
 */

let nextTensorId = 1;

/**
 * A batch of rows of shape `shape` each (a vector, or a sequence `[T, F]`),
 * not yet computed: what `nn.input` and a layer applied to a tensor return.
 */
export class Tensor {
  /**
   * @param {number[]} shape - feature shape, the batch axis excluded
   * @param {Layer|null} layer - the layer that produces it, null for an input
   * @param {Tensor[]} inputs - the tensors that layer was applied to
   */
  constructor(shape, layer = null, inputs = []) {
    this.id = nextTensorId++;
    /** The feature shape, the batch axis excluded: `[d]` or `[T, F]` (`T` null when open). */
    this.shape = shape.slice();
    this.layer = layer;
    this.inputs = inputs;
  }
}

/**
 * A layer, and the base class to extend for a custom one: a type, a
 * configuration, and the two things `model` needs of it,
 * `outputShape` and `compute`. Layers with parameters also implement `build`.
 *
 * nn's factories return a layer callable on tensors, `nn.dense(8)(x)`, a
 * function whose `layer` property is the instance. An instance applies with
 * `layer.apply(x)`, and `sequential` takes it as it is.
 */
export class Layer {
  /**
   * @param {string} type - the layer's type name, for `summary` and `toJSON`
   * @param {Object} config - what `toJSON` writes and `fromJSON` rebuilds from
   */
  constructor(type, config = {}) {
    /** The type name, as `summary` and the saved model show it. */
    this.type = type;
    /** The configuration `toJSON` saves and a registered `fromConfig` receives. */
    this.config = config;
    /** Assigned by `model` in graph order unless the config names the layer. */
    this.name = config.name ?? null;
  }

  /**
   * Feature shape of the output given the input feature shapes (batch axis
   * excluded; `null` for an open number of steps). Throw to refuse an input.
   * @param {Array<Array<number|null>>} _inputShapes - one shape per input tensor
   * @returns {Array<number|null>}
   */
  outputShape(_inputShapes) {
    throw new Error(`${this.type}: outputShape is not implemented`);
  }

  /**
   * Fresh parameters for these input shapes: a map of tensors
   * `{ data: Float64Array, shape }`, with `trainable: false` for one that is
   * saved but not trained. Layers without parameters return null.
   * @param {number[][]} _inputShapes
   * @param {{ float: () => number, normal: () => number }} _rng
   * @returns {Object<string, { data: Float64Array, shape: number[], trainable?: boolean }>|null}
   */
  build(_inputShapes, _rng) {
    return null;
  }

  /**
   * The layer's output on grad Vars.
   * @param {Object<string, import('@tangent.to/grad').Var>} _params - this layer's parameters as Vars
   * @param {import('@tangent.to/grad').Var[]} _inputs - one Var of shape [n, d] per input tensor
   * @param {Object} _ctx - `{ training, feed, name, n }`: the mode, the feed map
   *   (where a mask drawn by the loop is found under `${name}/mask`), the
   *   layer's name, and the batch size; `mask` (`[n, T]`, 1 for a real
   *   step) when a batch of sequences is padded
   * @returns {import('@tangent.to/grad').Var} the output, `[n, ...outputShape]`
   */
  compute(_params, _inputs, _ctx) {
    throw new Error(`${this.type}: compute is not implemented`);
  }

  /**
   * Inputs the training loop must draw for this layer per batch, as
   * `{ key: { kind: 'dropout'|'uniform', p, shape } }`, keyed by the feed name.
   * Null for a layer that needs none.
   * @returns {Object<string, { kind: 'dropout'|'uniform', p?: number, shape: Array<number|null> }>|null}
   */
  stochastic(_inputShapes, _name) {
    return null;
  }

  /**
   * A term added to the training objective, or null. Receives the layer's
   * parameter Vars and the feed Vars (for coefficients that depend on `N`).
   * @returns {import('@tangent.to/grad').Var|null}
   */
  regularizer(_params, _feed, _name) {
    return null;
  }

  /** How messages name the layer: its type, and its name when it was given one. */
  get label() {
    return this.config.name ? `${this.type} "${this.config.name}"` : this.type;
  }

  /**
   * Apply to tensors, recording the application: what calling the layer does.
   * @param {...Tensor} inputs
   * @returns {Tensor}
   */
  apply(...inputs) {
    for (const t of inputs) {
      if (!(t instanceof Tensor)) {
        throw new Error(`${this.label}: expected a tensor, got ${typeof t}. Layers apply to the output of nn.input() or of another layer.`);
      }
    }
    let shape;
    try {
      shape = this.outputShape(inputs.map((t) => t.shape));
    } catch (error) {
      // Messages start with the type; put the given name there too.
      const own = `${this.type}: `;
      throw new Error(error.message.startsWith(own) ? `${this.label}: ${error.message.slice(own.length)}` : `${this.label}: ${error.message}`);
    }
    return new Tensor(shape, this, inputs);
  }
}

/**
 * A layer as nn's factories return it: call it on a tensor, `nn.dense(8)(x)`,
 * to apply it; `.layer` is the `Layer` instance. One layer applied twice
 * shares its weights.
 * @typedef {((...inputs: Tensor[]) => Tensor) & { layer: Layer }} LayerFn
 */

/**
 * Make a layer callable: `dense(32)(x)`. The function carries the instance as
 * `.layer`, which is all `model` reads.
 * @param {Layer} layer
 * @returns {LayerFn}
 */
export function callable(layer) {
  const fn = (...inputs) => layer.apply(...inputs);
  fn.layer = layer;
  return fn;
}

/** The layer behind a callable, or the layer itself. */
export function layerOf(x) {
  if (x instanceof Layer) return x;
  if (typeof x === 'function' && x.layer instanceof Layer) return x.layer;
  throw new Error('expected a layer');
}

/**
 * A root tensor: `input(d)`, `d` features per row, or `input([T, F])`, a
 * sequence of `T` steps of `F` features per row. `T` may be `null`: the
 * sequences then have any length, and each batch is padded to its longest,
 * with a mask the recurrent layers read so padding changes nothing.
 * @param {number|Array<number|null>} shape - `d`, or `[steps, features]`
 * @returns {Tensor}
 * @example
 * const x = nn.input(4);           // rows of 4 features
 * const s = nn.input([null, 3]);   // sequences of any length, 3 features per step
 */
export function input(shape) {
  if (typeof shape === 'number') {
    if (!Number.isInteger(shape) || shape < 1) throw new Error(`input: needs a positive feature count, got ${shape}`);
    return new Tensor([shape]);
  }
  if (!Array.isArray(shape) || shape.length < 1 || shape.length > 2) {
    throw new Error(`input: expected a feature count or [steps, features], got ${JSON.stringify(shape)}`);
  }
  if (shape.length === 1) return input(shape[0]);
  const [T, F] = shape;
  if (T !== null && !(Number.isInteger(T) && T >= 1)) {
    throw new Error(`input: the number of steps must be a positive integer, or null for sequences of any length; got ${T}`);
  }
  if (!Number.isInteger(F) || F < 1) throw new Error(`input: needs a positive feature count per step, got ${F}`);
  return new Tensor([T, F]);
}

/** A shape for messages: `[T × 3]` with `T` for a length left open. */
export function shapeText(shape) {
  return `[${shape.map((d) => d ?? 'T').join(' × ')}]`;
}
