/**
 * `fromJSON`: the architecture back from `Model.toJSON()`. Layers rebuild
 * from their type and config through the registry below; a lambda layer
 * needs its function registered by name first.
 */

import { Layer, Tensor } from './graph.js';
import { Dense } from './layers/dense.js';
import { Add, Concat, Flatten, LAMBDA_NAMES, Lambda, Slice } from './layers/structural.js';
import { ConcreteDropout, Dropout } from './layers/dropout.js';
import { Bidirectional, Recurrent } from './layers/recurrent.js';
import { Embedding, LayerNorm } from './layers/normalization.js';
import { GlobalPool, MultiHeadAttention, PositionalEncoding, TransformerEncoder } from './layers/attention.js';
import { Conv1d, Pool1d } from './layers/convolution.js';
import { FourierFeatures } from './layers/fourier.js';
import { Model } from './model.js';
import { lossByName } from './losses.js';

const lambdas = new Map();
const customLayers = new Map();
/** Layer types fromJSON rebuilds without registration (a lambda still needs its function). */
export const BUILT_IN_LAYERS = new Set(['dense', 'concat', 'slice', 'add', 'flatten', 'dropout', 'concreteDropout', 'gru', 'lstm', 'lambda', 'layerNorm', 'embedding', 'bidirectional',
  'multiHeadAttention', 'transformerEncoder', 'positionalEncoding', 'globalPool', 'conv1d', 'maxPool1d', 'avgPool1d', 'fourierFeatures']);

/**
 * Register a custom layer type so a model using it can reload: `fromConfig`
 * receives the config the layer wrote (`layer.config`, its name included)
 * and returns the layer. Parameters are restored by the model afterwards.
 * Register in every worker too, for `fitMany` (a `setup` module).
 * @param {string} type - the `type` the layer passes to `super`
 * @param {(config: Object) => Layer} fromConfig
 * @returns {void}
 * @example
 * nn.registerLayer('scale', (config) => new Scale(config));
 */
export function registerLayer(type, fromConfig) {
  if (typeof type !== 'string' || !type || typeof fromConfig !== 'function') throw new Error('registerLayer(type, fromConfig)');
  if (BUILT_IN_LAYERS.has(type)) throw new Error(`registerLayer: "${type}" is a built-in layer type`);
  customLayers.set(type, fromConfig);
}

/**
 * Register a function so a model with a lambda layer of that name can reload,
 * and so `nn.lambda(fn)` saves that name. Register before building the model,
 * and in every worker for `fitMany`.
 * @param {string} name
 * @param {Function} fn - the lambda's function
 * @returns {void}
 */
export function registerLambda(name, fn) {
  if (typeof name !== 'string' || typeof fn !== 'function') throw new Error('registerLambda(name, fn)');
  lambdas.set(name, fn);
  LAMBDA_NAMES.set(fn, name);
}

/** A config with its registered functions (saved as `{ lambda: name }`) put back. */
function withFunctions(j) {
  const c = { ...j.config };
  for (const [k, v] of Object.entries(c)) {
    if (!v || typeof v !== 'object' || typeof v.lambda !== 'string' || Object.keys(v).length !== 1) continue;
    const fn = lambdas.get(v.lambda);
    if (!fn) throw new Error(`fromJSON: layer "${j.name}" needs its ${k} "${v.lambda}" registered with nn.registerLambda first`);
    c[k] = fn;
  }
  return c;
}

function buildLayer(j) {
  const c = withFunctions(j);
  switch (j.type) {
    case 'dense': return new Dense(c.units, c);
    case 'concat': return new Concat(c);
    case 'slice': return new Slice(c.start, c.size, c);
    case 'add': return new Add(c);
    case 'dropout': return new Dropout(c.rate, c);
    case 'concreteDropout': return new ConcreteDropout(buildLayer(j.inner), c);
    case 'gru':
    case 'lstm': return new Recurrent(j.type, c.units, c);
    case 'flatten': return new Flatten(c);
    case 'bidirectional': return new Bidirectional(buildLayer(j.inner), c);
    case 'layerNorm': return new LayerNorm(c);
    case 'multiHeadAttention': return new MultiHeadAttention(c.heads, c);
    case 'transformerEncoder': return new TransformerEncoder(c);
    case 'positionalEncoding': return new PositionalEncoding(c);
    case 'globalPool': return new GlobalPool(c);
    case 'embedding': return new Embedding(c.vocabulary, c.dim, c);
    case 'conv1d': return new Conv1d(c.filters, c.kernelSize, c);
    case 'maxPool1d': return new Pool1d('max', c.size, c);
    case 'avgPool1d': return new Pool1d('avg', c.size, c);
    case 'fourierFeatures': return new FourierFeatures(c.m, c);
    case 'lambda': {
      const fn = lambdas.get(c.fnName);
      if (!fn) throw new Error(`fromJSON: the lambda layer "${j.name}" needs its function "${c.fnName}" registered with nn.registerLambda first`);
      return new Lambda(fn, { ...c, fnName: c.fnName });
    }
    default: {
      const make = customLayers.get(j.type);
      if (!make) {
        throw new Error(`fromJSON: unknown layer type "${j.type}". A custom layer reloads once registered: nn.registerLayer("${j.type}", (config) => new YourLayer(config))`);
      }
      const layer = make({ ...c });
      if (!(layer instanceof Layer) || layer.type !== j.type) {
        throw new Error(`fromJSON: the function registered for "${j.type}" must return a layer of that type`);
      }
      return layer;
    }
  }
}

/**
 * Rebuild a model from what `model.toJSON()` returned (or its JSON text,
 * parsed): the same architecture, weights and target scaling, so it predicts
 * the same values. Custom layers, lambdas and losses must be registered first.
 * @param {Object} json - what `toJSON` returned
 * @param {Object} [options]
 * @param {Function} [options.loss] - required when the model was trained with
 *   a custom loss that was not registered
 * @returns {Model}
 * @example
 * const text = JSON.stringify(model);
 * const copy = nn.fromJSON(JSON.parse(text));
 */
export function fromJSON(json, options = {}) {
  if (!json || (json.format !== 'nn/1' && json.format !== 'nn/2')) {
    throw new Error(json?.format?.startsWith?.('nn/') ? `fromJSON: format ${json.format} is newer than this version of nn reads` : 'fromJSON: not a serialized nn model');
  }
  const layers = json.layers.map(buildLayer);
  const tensors = [];
  let input = null;
  for (const t of json.tensors) {
    if (t.layer === null) {
      input = new Tensor(t.shape);
      tensors.push(input);
    } else {
      tensors.push(layers[t.layer].apply(...t.inputs.map((i) => tensors[i])));
    }
  }
  let loss = options.loss;
  if (!loss) {
    const name = json.options.loss;
    if (!name) throw new Error('fromJSON: this model was trained with an unregistered custom loss; pass it as options.loss, or register it with nn.registerLoss before saving');
    loss = lossByName(name, json.options.lossArgs);
  }
  const model = new Model(input, tensors[json.output], { loss, normalizeY: json.options.normalizeY, seed: json.seed, name: json.name });
  model.setParams(json.params);
  model.yStats = json.yStats ?? null;
  return model;
}

export { Layer };
