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

/** A batch of rows of shape `shape` each (a vector, or a sequence `[T, F]`), not yet computed. */
export class Tensor {
  /**
   * @param {number[]} shape - feature shape, the batch axis excluded
   * @param {Layer|null} layer - the layer that produces it, null for an input
   * @param {Tensor[]} inputs - the tensors that layer was applied to
   */
  constructor(shape, layer = null, inputs = []) {
    this.id = nextTensorId++;
    this.shape = shape.slice();
    this.layer = layer;
    this.inputs = inputs;
  }
}

/**
 * A layer: a type, a configuration, and the two things `model` needs of it,
 * `outputShape` and `compute`. Layers with parameters also implement `build`.
 *
 * A layer is called on tensors, `layer(x)`, and returns a tensor. The callable
 * is a function whose `layer` property is the instance; see {@link callable}.
 */
export class Layer {
  /**
   * @param {string} type - the layer's type name, for `summary` and `toJSON`
   * @param {Object} config - what `toJSON` writes and `fromJSON` rebuilds from
   */
  constructor(type, config = {}) {
    this.type = type;
    this.config = config;
    /** Assigned by `model` in graph order unless the config names the layer. */
    this.name = config.name ?? null;
  }

  /** Feature shape of the output given the input feature shapes. */
  outputShape(_inputShapes) {
    throw new Error(`${this.type}: outputShape is not implemented`);
  }

  /**
   * Fresh parameters for these input shapes: a map of tensors
   * `{ data: Float64Array, shape }`, with `trainable: false` for one that is
   * saved but not trained. Layers without parameters return null.
   * @param {number[][]} _inputShapes
   * @param {{ float: () => number, normal: () => number }} _rng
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
   *   layer's name, and the batch size
   */
  compute(_params, _inputs, _ctx) {
    throw new Error(`${this.type}: compute is not implemented`);
  }

  /**
   * Inputs the training loop must draw for this layer per batch, as
   * `{ key: { kind: 'dropout'|'uniform', p, shape } }`, keyed by the feed name.
   * Null for a layer that needs none.
   */
  stochastic(_inputShapes, _name) {
    return null;
  }

  /**
   * A term added to the training objective, or null. Receives the layer's
   * parameter Vars and the feed Vars (for coefficients that depend on `N`).
   */
  regularizer(_params, _feed, _name) {
    return null;
  }

  /** How messages name the layer: its type, and its name when it was given one. */
  get label() {
    return this.config.name ? `${this.type} "${this.config.name}"` : this.type;
  }

  /** Apply to tensors, recording the application. */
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
 * Make a layer callable: `dense(32)(x)`. The function carries the instance as
 * `.layer`, which is all `model` reads.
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
 * @param {number|Array<number|null>} shape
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
