/**
 * @tangent.to/nn - neural networks on the tangent tape.
 *
 * A functional layer API traced into a graph, differentiated by
 * @tangent.to/grad, trained with @tangent.to/opt's update rules, seeded by
 * @tangent.to/proba, with likelihood losses over proba's densities. See
 * docs/DESIGN-0.1.md.
 *
 * @example
 * import nn from '@tangent.to/nn';
 * const x = nn.input(4);
 * const h = nn.dense(8, { activation: 'relu' })(x);
 * const model = nn.model(x, nn.dense(1)(h), { loss: 'mse', seed: 1 });
 * await model.fit(X, y, { optimizer: 'lbfgs' });
 * model.predict(Xnew);
 */

/**
 * The type of a layer as nn's factories return it (a type, not a value): call
 * it on a tensor, `nn.dense(8)(x)`, to apply it; `.layer` is the `Layer`
 * instance. One layer applied twice shares its weights.
 * @typedef {((...inputs: Tensor[]) => Tensor) & { layer: Layer }} LayerFn
 */

export { version } from './version.js';
export { help } from './help.js';
/** The grad nn computes with: custom layers and losses use these Vars and ops. */
export * as grad from '@tangent.to/grad';
export { Tensor, Layer, input } from './graph.js';
export { dense, activations } from './layers/dense.js';
export { concat, slice, add, lambda, flatten } from './layers/structural.js';
export { dropout, concreteDropout } from './layers/dropout.js';
export { gru, lstm, bidirectional } from './layers/recurrent.js';
export { layerNorm, embedding } from './layers/normalization.js';
export { multiHeadAttention, transformerEncoder, positionalEncoding, globalPool } from './layers/attention.js';
export { conv1d, maxPool1d, avgPool1d } from './layers/convolution.js';
export { fourierFeatures } from './layers/fourier.js';
export { Model, model } from './model.js';
export { fromJSON, registerLambda, registerLayer } from './serialize.js';
export { sequential } from './sequential.js';
export { ensemble } from './ensemble.js';
export { fitMany, serveWorker } from './parallel.js';
export { checkGradients } from './check.js';
export * as losses from './losses.js';
export { registerLoss } from './losses.js';
export * as callbacks from './callbacks.js';

import { Tensor, Layer, input } from './graph.js';
import { dense, activations } from './layers/dense.js';
import { concat, slice, add, lambda, flatten } from './layers/structural.js';
import { dropout, concreteDropout } from './layers/dropout.js';
import { gru, lstm, bidirectional } from './layers/recurrent.js';
import { layerNorm, embedding } from './layers/normalization.js';
import { multiHeadAttention, transformerEncoder, positionalEncoding, globalPool } from './layers/attention.js';
import { conv1d, maxPool1d, avgPool1d } from './layers/convolution.js';
import { fourierFeatures } from './layers/fourier.js';
import { Model, model } from './model.js';
import { fromJSON, registerLambda, registerLayer } from './serialize.js';
import { sequential } from './sequential.js';
import { ensemble } from './ensemble.js';
import { fitMany } from './parallel.js';
import { checkGradients } from './check.js';
import * as losses from './losses.js';
import { registerLoss } from './losses.js';
import * as callbacks from './callbacks.js';
import * as grad from '@tangent.to/grad';
import { version } from './version.js';
import { help } from './help.js';

export default {
  help, version, Tensor, Layer, input, dense, activations, concat, slice, add, lambda, flatten, dropout, concreteDropout, gru, lstm, bidirectional, layerNorm, embedding,
  multiHeadAttention, transformerEncoder, positionalEncoding, globalPool, conv1d, maxPool1d, avgPool1d, fourierFeatures,
  Model, model, sequential, fromJSON, registerLambda, registerLayer, registerLoss, ensemble, fitMany, checkGradients, losses, callbacks, grad,
};
