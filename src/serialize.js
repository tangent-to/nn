/**
 * `fromJSON`: the architecture back from `Model.toJSON()`. Layers rebuild
 * from their type and config through the registry below; a lambda layer
 * needs its function registered by name first.
 */

import { Layer, Tensor } from './graph.js';
import { Dense } from './layers/dense.js';
import { Add, Concat, Lambda, Slice } from './layers/structural.js';
import { ConcreteDropout, Dropout } from './layers/dropout.js';
import { Recurrent } from './layers/recurrent.js';
import { Model } from './model.js';
import { losses } from './losses.js';

const lambdas = new Map();

/** Register a function so a model with a lambda layer of that name can reload. */
export function registerLambda(name, fn) {
  if (typeof name !== 'string' || typeof fn !== 'function') throw new Error('registerLambda(name, fn)');
  lambdas.set(name, fn);
}

function buildLayer(j) {
  const c = j.config;
  switch (j.type) {
    case 'dense': return new Dense(c.units, c);
    case 'concat': return new Concat(c);
    case 'slice': return new Slice(c.start, c.size, c);
    case 'add': return new Add(c);
    case 'dropout': return new Dropout(c.rate, c);
    case 'concreteDropout': return new ConcreteDropout(buildLayer(j.inner), c);
    case 'gru':
    case 'lstm': return new Recurrent(j.type, c.units, c);
    case 'lambda': {
      const fn = lambdas.get(c.fnName);
      if (!fn) throw new Error(`fromJSON: the lambda layer "${j.name}" needs its function "${c.fnName}" registered with nn.registerLambda first`);
      return new Lambda(fn, { ...c, fnName: c.fnName });
    }
    default: throw new Error(`fromJSON: unknown layer type "${j.type}"`);
  }
}

/**
 * @param {Object} json - what `toJSON` returned
 * @param {Object} [options]
 * @param {Function} [options.loss] - required when the model was trained with a custom loss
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
    if (!name) throw new Error('fromJSON: this model was trained with a custom loss; pass it as options.loss');
    const found = losses[name];
    loss = found.head ? found : found();
  }
  const model = new Model(input, tensors[json.output], { loss, normalizeY: json.options.normalizeY, seed: json.seed, name: json.name });
  model.setParams(json.params);
  model.yStats = json.yStats ?? null;
  return model;
}

export { Layer };
