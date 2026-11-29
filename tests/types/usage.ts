// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import nn, { callbacks, dense, help, input, model, sequential, version } from '@tangent.to/nn';
import type { LayerFn, Model } from '@tangent.to/nn';

const X: number[][] = [[0, 1], [1, 0], [1, 1]];
const y: number[] = [1, 1, 0];

const x = input(2);
const hidden: LayerFn = dense(8, { activation: 'relu' });
const m: Model = model(x, dense(1)(nn.dropout(0.1)(hidden(x))), { loss: 'mse', seed: 1 });
const s: Model = sequential([input(2), dense(4, { activation: 'tanh' }), dense(1)], { normalizeY: true });

async function train() {
  const history = await m.fit(X, y, {
    epochs: 5, batchSize: 2, optimizer: 'adam', validationSplit: 0.3,
    callbacks: [callbacks.earlyStopping({ patience: 2 })],
    onEpochEnd: (epoch, logs) => console.log(epoch, logs.loss),
  });
  const losses: number[] = history.loss;
  const point: number[] = m.predict(X);
  const mc: { mean: number[]; std: number[] } = m.predict(X, { samples: 10, seed: 1 });
  const sync: number[] = s.fitSync(X, y, { epochs: 1 }).loss;
  const copy: Model = nn.fromJSON(m.toJSON());
  const text: string = m.summary() + version + (await help('Model'));
  return { losses, point, mc, sync, copy, text };
}
// @ts-expect-error: the optimizer is one of nn's
m.fit(X, y, { optimizer: 'adamw' });
export { train };
