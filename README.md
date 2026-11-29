# @tangent.to/nn

Neural networks for JavaScript: a functional layer API in the spirit of
Keras, differentiated by [grad](https://github.com/tangent-to/grad), trained
with [opt](https://github.com/tangent-to/opt)'s update rules, with likelihood
losses from [proba](https://github.com/tangent-to/proba). A model saves to one
JSON file. Runs in Node, Deno and browsers.

```sh
npm install @tangent.to/nn      # or: deno add jsr:@tangent/nn
```

Types ship with the package. In a notebook, `await nn.help('dense')` returns
an export's documentation; `llms-full.txt` in the package holds all of it.

```js
import nn from '@tangent.to/nn';

const X = Array.from({ length: 200 }, (_, i) => [Math.sin(i), Math.cos(3 * i)]);
const y = X.map(([a, b]) => a + b * b);

const x = nn.input(2);
const h = nn.dropout(0.1)(nn.dense(32, { activation: 'relu' })(x));
const out = nn.dense(2)(h);                                // [mean, log sd]
const model = nn.model(x, out, { loss: 'gaussianNLL', normalizeY: true, seed: 42 });

await model.fit(X, y, {
  epochs: 200, validationSplit: 0.1,
  callbacks: [nn.callbacks.earlyStopping({ patience: 20 })],
});

model.predict([[0.5, 0.2]]);                  // point prediction, dropout off
model.predict([[0.5, 0.2]], { samples: 200 }); // { mean, std, epistemic, aleatoric }
const copy = nn.fromJSON(JSON.parse(JSON.stringify(model))); // predicts the same
```

## Layers

- `input(d)` for a vector per row, `input([steps, features])` for a sequence
  (`steps` may be `null`).
- `dense(units, { activation, useBias, init })`; activations `linear`, `relu`,
  `tanh`, `sigmoid`, `softplus`, `elu`, `gelu`, `softmax`, or a function of the Var.
- `concat`, `slice`, `add` (residual), `flatten`, `lambda(fn)` (a function in grad ops).
- `dropout(rate)`; `concreteDropout(denseLayer, { perFeature, temperature, priorLengthScale })`
  learns its rate, one per input feature with `perFeature`.
- `gru(units)`, `lstm(units)`, `bidirectional(layer)`; `layerNorm()`;
  `embedding(vocabulary, dim)`.
- `multiHeadAttention(heads)`, `transformerEncoder({ heads, ffDim })`,
  `positionalEncoding()`, `globalPool()`.
- `conv1d(filters, kernelSize, { stride, padding, dilation, activation })`
  (`'valid'` or `'same'`), `maxPool1d(size, { stride })`, `avgPool1d(size, { stride })`:
  PyTorch's, over the steps of a sequence. Sequences of any length take `'same'`.
- `fourierFeatures(m, { scale, learnable, seed })`: `[cos 2πxB, sin 2πxB]`, `B`
  from `N(0, scale²)`, saved, and fixed unless `learnable`.

```js
const model = nn.sequential([
  nn.input([200, 1]),                      // a spectrum: each row 200 numbers
  nn.conv1d(8, 7, { activation: 'relu' }),
  nn.maxPool1d(2),
  nn.conv1d(16, 5, { dilation: 2, activation: 'relu' }),
  nn.globalPool(),
  nn.dense(1),
], { seed: 1 });
await model.fit(spectra, y, { epochs: 100 });
```

A layer applied twice shares its weights. `nn.sequential([nn.input(4),
nn.dense(16), nn.dense(1)], options)` builds the same model as the functional
API for a plain stack.

## Losses

`mse`, `mae`, `huber(delta)`, and likelihoods: `gaussianNLL` on a
`[mean, log sd]` output, `studentTNLL({ nu })`, `poissonNLL` on a log-rate,
`binaryCrossEntropy` on a logit, `crossEntropy` on one logit per class (targets
as labels `0 … K−1` or probability rows; `predict` returns probabilities). A
custom loss is a function `(yPred, yTrue, w)`; `registerLoss(name, loss)` saves
it by name. `sampleWeight` in `fit` weights rows; a weight of 0 leaves out a
missing target.

## Training

`fit` is asynchronous and yields every epoch; `fitSync` does not. Optimizers:
`adam` (default), `sgd`, `momentum`, `rmsprop` by mini-batch, `lbfgs` on the
full batch. Options include `normalizeY`, `validationSplit` or
`validationData`, `metrics`, `clipNorm`, `signal` (an `AbortSignal`),
callbacks (`earlyStopping`, which restores the best weights,
`learningRateScheduler`, `modelCheckpoint`) and `onEpochEnd`.

Also on a model: `predict(X, { samples })` for Monte Carlo dropout,
`predict(X, { returnStd: true })` for a Gaussian head's noise,
`predictGradient(x)`, `evaluate(X, y, { metrics })`, `summary()`, `clone()`.
`nn.ensemble(model, X, y, { members })` fits several copies and predicts
`{ mean, std, epistemic, aleatoric }`. `nn.checkGradients(model, X, y)` checks
a custom loss or layer.

## Sequences

```js
const x = nn.input([null, 3]);                      // any number of steps, 3 features each
const h = nn.gru(32, { returnSequences: true })(x); // every step: [T, 32]
const out = nn.dense(1)(nn.lstm(16)(h));            // last step, then a head
const model = nn.model(x, out, { normalizeY: true, seed: 1 });
await model.fit(sequences, y, { epochs: 50, batchSize: 32 });
model.predict([[[0.1, 2, -1], [0.3, 1, 0]]]);       // one sequence of two steps
```

A row is an array of steps, each an array of features. Sequences may differ in
length: batches are padded and masked, so a sequence predicts the same alone
as in a batch. `input([T, F])` fixes the length. `dense` on a sequence applies
at every step. A model whose output keeps the time axis takes a target per
real step (`y[i]` as long as sequence `i`). GRU and LSTM follow PyTorch's
equations with Keras's initialization.

## Transformers

```js
const model = nn.sequential([
  nn.input([null, 8]),
  nn.positionalEncoding(),
  nn.transformerEncoder({ heads: 2, ffDim: 32, dropout: 0.1, normFirst: true }),
  nn.transformerEncoder({ heads: 2, ffDim: 32, dropout: 0.1, normFirst: true }),
  nn.globalPool(),                                  // mean over the real steps
  nn.dense(3),
], { loss: 'crossEntropy' });
```

`multiHeadAttention` and `transformerEncoder` match PyTorch's
`MultiheadAttention` and `TransformerEncoderLayer`. Padded steps are masked.
Without `globalPool` the output keeps the time axis.

## Saving

`JSON.stringify(model)` writes the architecture, weights and target scaling;
`nn.fromJSON(json)` rebuilds a model that predicts the same values. A model
nn 0.1 could rebuild is written as `nn/1`, which nn 0.1 reads; others as `nn/2`.

To resume an interrupted run, `fit(X, y, { onCheckpoint })` hands over the
training state as JSON at the end of each epoch (or every `checkpointEvery`):

```js
const model = nn.fromJSON(checkpoint.model);
await model.fit(X, y, { ...sameOptions, resume: checkpoint });
```

The resumed run ends with the same weights and history as an uninterrupted
one. It needs the same data, optimizer and batch size, and fresh callbacks of
the same kinds; anything else is refused. A custom callback with state
implements `getState` and `setState`.

## Custom layers

```js
const { mul } = nn.grad;   // use nn's own grad

class Scale extends nn.Layer {
  constructor(config = {}) { super('scale', { name: config.name }); }
  outputShape([shape]) { return shape.slice(); }
  build([shape]) { const d = shape.at(-1); return { s: { data: new Float64Array(d).fill(1), shape: [d] } }; }
  compute(params, [x]) { return mul(x, params.s); }
}

nn.registerLayer('scale', (config) => new Scale(config)); // so fromJSON can rebuild it
const model = nn.sequential([nn.input(3), new Scale(), nn.dense(1)]);
```

A lambda reloads once its function is registered with `registerLambda(name, fn)`.

## Fitting in parallel

`fitMany` fits independent models, such as cross-validation folds, in
workers; `ensemble` takes `workers` too. Each model is fitted in place and
ends exactly as `fit` would leave it in one thread. `workers: 'auto'` uses
the cores but one; where no worker can start, the fits run in the calling
thread.

```js
const jobs = folds.map((f) => ({ model: template.clone(), X: f.X, y: f.y, options: { epochs: 50 } }));
const histories = await nn.fitMany(jobs, { workers: 'auto' });
const { members, predict } = await nn.ensemble(template, X, y, { members: 5, workers: 5 });
```

One model trains in parallel with `fit(X, y, { workers: 4 })`: each batch's
gradient is computed by the workers on shards of its rows and summed here,
where the loop, callbacks and updates stay. The result is reproducible for a
given number of workers and differs from one thread by rounding only. It pays
when a batch takes milliseconds: 1.6–3× with 2–4 workers for the GRU, LSTM and
transformer of `bench/` on a 4-core laptop, while a small dense network gets slower.
It takes `setup` and `createWorker` as below; `fitSync` and L-BFGS refuse it.

Callbacks, `onEpochEnd`, metrics and `onCheckpoint` run in the calling
thread, so they can draw progress; what they change goes back to the worker.
Jobs that share a model, a callback, an `onEpochEnd` or an `onCheckpoint` fit
one after another, in order; give each job its own to fit them at once.

Custom layers, lambdas and losses must be registered in every worker. A
`setup` module does it: its default export is called with the worker's
`{ nn, grad }`. A bundled application with custom code can instead start its
own workers with `createWorker`, from a module that registers the code and
calls `serveWorker()`.

```js
// layers.js: no imports; nn and grad come in as arguments
export default function register({ nn, grad }) {
  const double = (v) => grad.mul(v, 2);
  nn.registerLambda('double', double);
  return { double };
}

// the application
import register from './layers.js';
const { double } = register({ nn, grad: nn.grad });   // here, to build the model
await nn.fitMany(jobs, { workers: 4, setup: new URL('./layers.js', import.meta.url) });

// or, bundled: fit-worker.js
import nn, { serveWorker } from '@tangent.to/nn';
import register from './layers.js';
register({ nn, grad: nn.grad });
serveWorker();

// the application
await nn.fitMany(jobs, {
  workers: 4,
  createWorker: () => new Worker(new URL('./fit-worker.js', import.meta.url), { type: 'module' }),
});
```

## Validation

GRU, LSTM, bidirectional layers, attention, encoder blocks, layer
normalization, embeddings, softmax and cross-entropy are checked against
PyTorch (values and gradients) and base R in float64, to 1e-12
(`npm run references` regenerates the fixtures). `npm run test:runtimes`
checks parallel fitting in Node, Deno and browsers; `npm run test:bundlers`
checks Vite and webpack.

## Limits

- Dense, recurrent, 1D convolutional and transformer-encoder networks only: no
  2D convolutions, causal attention or stateful recurrent layers.
- float64 on the CPU, no GPU: for small models on scientific data.
- Monte Carlo dropout intervals are not calibrated; calibrate on held-out
  residuals, or use `ensemble`.

Part of the [tangent suite](https://github.com/tangent-to). GPL-3.0.
