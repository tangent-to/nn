import { Layer, Tensor, layerOf } from './graph.js';
import { Model } from './model.js';

/**
 * A stack of layers, each applied to the previous one's output:
 *
 *   nn.sequential([nn.input(4), nn.dense(16, { activation: 'relu' }), nn.dense(1)], { loss: 'mse' })
 *
 * The first item is the input, the rest are layers. The result is the same
 * model the functional API builds from the same layers, with the same
 * `summary`, `toJSON` and everything else; `sequential` only writes the
 * chaining. `concat`, `slice` and `add` join or split tensors, so they belong
 * in the functional API.
 * @param {Array<Tensor|import('./graph.js').LayerFn|Layer>} items - `[nn.input(shape), layer, ...]`
 * @param {ConstructorParameters<typeof Model>[2]} [options] - as for
 *   `nn.model`: `{ loss, normalizeY, seed, name }`
 * @returns {Model}
 * @example
 * const model = nn.sequential([
 *   nn.input(4),
 *   nn.dense(16, { activation: 'relu' }),
 *   nn.dense(1),
 * ], { loss: 'mse', seed: 1 });
 */
export function sequential(items, options) {
  if (!Array.isArray(items) || items.length < 2) {
    throw new Error('sequential: expected [nn.input(shape), layer, ...], with at least one layer');
  }
  const [input, ...layers] = items;
  if (!(input instanceof Tensor) || input.layer !== null) {
    throw new Error('sequential: the first item must be nn.input(shape)');
  }
  let h = input;
  layers.forEach((item, k) => {
    const position = `sequential: layer ${k + 1}`;
    let layer;
    try {
      layer = layerOf(item);
    } catch {
      const what = item instanceof Tensor ? 'a tensor' : typeof item;
      throw new Error(`${position} is ${what}, not a layer. Pass the layer itself, nn.dense(8), not nn.dense(8)(x); concat, slice and add join tensors and belong in the functional API.`);
    }
    try {
      h = layer.apply(h);
    } catch (error) {
      throw new Error(`${position}, ${error.message}`);
    }
  });
  return new Model(input, h, options);
}

export { Layer };
