# @tangent.to/nn

Neural networks on the tangent tape. A functional layer API in the spirit of
Keras, with branches, dropout and concrete dropout, differentiated by
[grad](https://github.com/tangent-to/grad), trained with
[opt](https://github.com/tangent-to/opt)'s update rules, seeded by
[proba](https://github.com/tangent-to/proba), whose densities are the
likelihood losses; exportable as one JSON file for an app.

```js
import nn from "@tangent.to/nn";

const x    = nn.input(37);                              // 24 soil + 12 tissue + cycle
const soil = nn.dense(32, { activation: "relu" })(nn.slice(x, 0, 24));
const leaf = nn.dense(16, { activation: "relu" })(nn.slice(x, 24, 12));
const h    = nn.concreteDropout(nn.dense(32, { activation: "tanh" }))(
               nn.concat([soil, leaf, nn.slice(x, 36, 1)]));
const out  = nn.dense(2)(h);                              // [mean, log sd]

const model = nn.model(x, out, { loss: "gaussianNLL", normalizeY: true, seed: 42 });
await model.fit(X, y, {
  epochs: 300, batchSize: 32, validationSplit: 0.1,
  callbacks: [nn.callbacks.earlyStopping({ patience: 20 })],
  onEpochEnd: (epoch, logs) => console.log(epoch, logs.valLoss),
});

model.predict(Xnew);                       // point prediction, dropout off
model.predict(Xnew, { samples: 200 });     // { mean, std, epistemic, aleatoric }
model.predict(Xnew, { returnStd: true });  // the noise column alone
model.predictGradient(xnew);               // d mean / d x, as the GP gives it
JSON.stringify(model);                     // architecture + weights, for an app
```

## What is in it

**Layers.** `input(d)` or `input([steps, features])`, `dense(units, { activation, useBias, init })` with
`linear`, `relu`, `tanh`, `sigmoid`, `softplus`, `elu`, `gelu` or a function
of the Var; `concat`, `slice`, `add` (a residual connection); `dropout(rate)`;
`concreteDropout(denseLayer, { perFeature, temperature, priorLengthScale })`,
which learns its rate, one per input feature with `perFeature`, a relevance
per variable; `gru(units)` and `lstm(units)` over sequences; `layerNorm()`;
`embedding(vocabulary, dim)` for a categorical column or a sequence of
tokens; `multiHeadAttention(heads)`, `transformerEncoder({ heads, ffDim })`,
`positionalEncoding()` and `globalPool()` for transformers; `flatten()`;
`lambda(fn)`, the escape hatch, a function of the input Var in grad ops. A
layer applied twice shares its weights. A plain stack is
`nn.sequential([nn.input(4), nn.dense(16, { activation: 'relu' }), nn.dense(1)], options)`:
the same model the functional API builds, saved the same way.

**Losses.** `mse`, `mae`, `huber(delta)`, and the likelihood losses over
proba's densities: `gaussianNLL` on a `[mean, log sd]` output, `studentTNLL({
nu })` for robust regression, `poissonNLL` on a log-rate for counts,
`binaryCrossEntropy` on a logit, `crossEntropy` on one logit per class
(targets as class labels `0 … K−1` or rows of probabilities; `predict`
returns the class probabilities). Every loss takes `(yPred, yTrue, w)`, a
weight per row: `sampleWeight` in `fit` is how a missing target is left out.

**`fit`.** Asynchronous, yielding every epoch (`fitSync` for a synchronous caller); `adam`, `sgd`, `momentum`,
`rmsprop` by mini-batch, or `lbfgs` on the full batch with the tape's exact
gradient, which on a few hundred rows is the right tool. `normalizeY`,
`validationSplit` or `validationData`, `metrics`, `clipNorm`, an
`AbortSignal`, `earlyStopping` that restores the best weights, a learning-rate
schedule, and a non-finite loss that says what usually causes it.

**Around the model.** `clone()` for a cross-validation fold or a bootstrap
refit; `ensemble(model, X, y, { members, workers })`; `fitMany(jobs, { workers })`
for independent fits in parallel; `checkGradients(model, X, y)`
for whoever writes a loss or a lambda layer; `evaluate(X, y, { metrics })`;
`summary()`; `toJSON` and `fromJSON`.

## Fitting in parallel

Ensemble members and cross-validation folds are independent fits.
`fitMany` runs them in workers and fits every model in place:

```js
// folds: [{ X, y }, …], each fold's training rows
const jobs = folds.map((f) => ({ model: template.clone(), X: f.X, y: f.y, options: { epochs: 50 } }));
const histories = await nn.fitMany(jobs, { workers: 'auto' }); // the cores but one
const members = await nn.ensemble(template, X, y, { members: 5, workers: 5 });
```

A model fitted in a worker is bit for bit the model `fit` makes in the
calling thread, so the number of workers changes the time and nothing else.
It works in Node, Deno and browsers, from the page and from inside a worker
(a notebook kernel), with nn loaded from a CDN, a file or `node_modules`:
`npm run test:runtimes` checks all of these. Where no worker can start, the
fits run one after another, with the same results.

Functions stay in the thread that wrote them, and the worker asks for
them: a job's callbacks, `onEpochEnd`, metrics and `onCheckpoint` run in the
calling thread, in the order a one-thread fit calls them, with `ctx.model`
holding the worker's current weights; what they change (`ctx.stop`, the
learning rate, the weights) goes back to the worker. A notebook can draw
progress from a worker's fit that way. `earlyStopping` and `modelCheckpoint`
are rebuilt in the worker, and their state copied back, so `getBest()`
works as usual. An `AbortSignal` is relayed.

Jobs that share a model, a callback object, an `onEpochEnd` or an
`onCheckpoint` function fit one after another, in their order, so what
they share sees what it would in one thread; give each job its own to fit
them at the same time. Metrics and `learningRateScheduler` may be shared.
Two different functions writing to one variable cannot be detected: keep
such state per job. `ensemble` gives each member its own `earlyStopping`
and `modelCheckpoint`; `fit` may be a function of the member's index.

Code a model needs *inside* the fit has to exist in the worker. A custom
layer, a lambda or a custom loss is registered under a name
(`registerLayer`, `registerLambda`, `registerLoss`), in the calling thread
and in every worker, by a `setup` module whose default export is called
with the worker's own nn and grad:

```js
// layers.js: no imports, so no URL to keep in step with nn's
export function register({ nn, grad }) {
  nn.registerLambda('double', (v) => grad.mul(v, 2));
}
export default register;

// the application
import { register } from './layers.js';
register({ nn, grad: nn.grad });          // here
await nn.fitMany(jobs, { workers: 4, setup: [new URL('./layers.js', import.meta.url)] });
```

Write custom code with `nn.grad` rather than a grad imported on its own:
on a CDN they can differ by URL, and a second copy of grad is refused by
name rather than silently mixed. In a notebook the setup module can be a
cell's text, `URL.createObjectURL(new Blob([code], { type: 'text/javascript' }))`.
Without a setup module such a job is refused with `workers: n` and fitted
in the calling thread with `workers: 'auto'`.

Bundled applications need nothing for nn's own layers: Vite and webpack
find nn's worker and build it (Parcel documents the same form; untested).
For custom code an application can start its own workers, which its bundler builds with everything they
import:

```js
// fit-worker.js
import nn, { serveWorker } from '@tangent.to/nn';
import { register } from './layers.js';
register({ nn, grad: nn.grad });
serveWorker();

// the application
await nn.fitMany(jobs, {
  workers: 4,
  createWorker: () => new Worker(new URL('./fit-worker.js', import.meta.url), { type: 'module' }),
});
```

## Transformers

```js
const model = nn.sequential([
  nn.input([null, 8]),                                // sequences of 8 features, any length
  nn.positionalEncoding(),                            // attention is blind to order without it
  nn.transformerEncoder({ heads: 2, ffDim: 32, dropout: 0.1, normFirst: true }),
  nn.transformerEncoder({ heads: 2, ffDim: 32, dropout: 0.1, normFirst: true }),
  nn.globalPool(),                                    // mean over the real steps: one vector per sequence
  nn.dense(3),
], { loss: 'crossEntropy' });
```

`multiHeadAttention` and `transformerEncoder` are PyTorch's
`MultiheadAttention` and `TransformerEncoderLayer`, checked against them and
against base R. Padded steps are masked out of the attention, so a sequence
gives the same output, bit for bit, alone or in a batch. Leave out
`globalPool` and the encoder's output keeps the time axis, for a target at
every step.

## Saving

Two things can be saved, with two guarantees.

- **The model, for predictions.** `JSON.stringify(model)` writes the
  architecture, the weights and the target scaling; `nn.fromJSON` rebuilds a
  model that predicts the same values, bit for bit. A dense model is written
  as `nn/1`, which nn 0.1 reads; one with sequences or newer layers as `nn/2`.
- **A training run, to resume.** `fit(X, y, { onCheckpoint })` hands over, at
  the end of every epoch (or every `checkpointEvery`), the run's state as
  JSON data: the model, the optimizer's moments, the random generator's
  position, the train/validation split, the shuffle order, the history and
  the callbacks' state. After a crash or an `AbortSignal`,

  ```js
  const model = nn.fromJSON(checkpoint.model);
  await model.fit(X, y, { ...sameOptions, resume: checkpoint });
  ```

  continues to exactly the weights and history the uninterrupted run would
  have reached: same data, same optimizer and batch size, freshly made
  callbacks of the same kinds (a resume on anything else is refused). A
  callback with state of its own implements `getState` and `setState`.

## Custom layers

A layer is a class with `outputShape`, `build` for its parameters, and
`compute` in grad ops:

```js
import { mul } from '@tangent.to/grad';

class Scale extends nn.Layer {
  constructor(config = {}) { super('scale', { name: config.name }); }
  outputShape([shape]) { return shape.slice(); }
  build([shape]) { const d = shape.at(-1); return { s: { data: new Float64Array(d).fill(1), shape: [d] } }; }
  compute(params, [x]) { return mul(x, params.s); }
}

const model = nn.sequential([nn.input(3), new Scale(), nn.dense(1)]);
nn.registerLayer('scale', (config) => new Scale(config)); // so fromJSON can rebuild it
```

A layer whose `compute` returns another shape than its `outputShape`
declared is stopped at the first pass, by name, as is a shape a layer cannot
take when it is applied.

## Sequences

```js
const x = nn.input([null, 3]);                      // any number of steps, 3 features each
const h = nn.gru(32, { returnSequences: true })(x); // [T, 32]: every step
const out = nn.dense(1)(nn.lstm(16)(h));            // the last step, [16], then a head

const model = nn.model(x, out, { normalizeY: true, seed: 1 });
model.summary();                                    // shapes per layer, T for the open length
await model.fit(sequences, y, { epochs: 50, batchSize: 32 });
model.predict([[[0.1, 2, -1], [0.3, 1, 0]]]);      // one sequence of two steps
```

A row is a sequence: an array of steps, each an array of the features (or
one number when there is one feature). Sequences may differ in length.
`fit` and `predict` pad a batch at the end and pass a mask that the
recurrent layers read, so a padded step changes neither the state nor the
gradient: a sequence gives exactly the same prediction alone as inside a
batch. `input([T, F])` fixes the length at `T` instead, padding shorter
sequences and refusing longer ones. A `dense` layer on a sequence applies the
same weights at every step.

The GRU and LSTM are PyTorch's, gate for gate (the GRU with its two biases,
the reset gate applied after the recurrent product), from a zero state, with
Keras's initialization: Glorot-uniform input weights, orthogonal recurrent
weights, and the LSTM's forget bias at 1. On padded, masked batches they are
checked against PyTorch's outputs and gradients for each sequence run alone,
and against the equations written out in base R, in float64.

`nn.bidirectional(nn.gru(H))` reads each sequence both ways, with two sets
of weights, and joins the two on the last axis.

The output is one vector per row, or one per step: a model whose last layer
keeps the time axis (`returnSequences: true`, then `dense` per step) takes a
target at every real step, `y[i]` as long as sequence `i`, any loss included
`crossEntropy`; `predict` returns one prediction per real step. A GRU of 64
units over 100 steps of 10 features trains at about 8 seconds per thousand
sequences, on one core.

The design note, [`docs/DESIGN-0.1.md`](docs/DESIGN-0.1.md), records why
this is a package of its own, what it borrows from the rest of the suite, the
two grad releases it depends on, and the order of work.

## Where it stops

Dense, recurrent and transformer networks, with an output per row or per
step. Stateful recurrent layers, decoders with causal attention, and
convolutions are not there yet. Everything runs in float64, one fit per CPU
core (`fitMany` spreads independent fits over cores):
a transformer encoder of width 16 over 100 steps trains at about 4 seconds
per thousand sequences, so this is for small models on scientific data, not
for language models. See
[`docs/DESIGN-0.2.md`](docs/DESIGN-0.2.md). No GPU. Monte Carlo dropout's intervals are not calibrated on their
own; the model reports the epistemic and aleatoric parts so a conformal
factor from held-out residuals can be applied, and `ensemble` is the better
default when five fits are affordable.

Part of the [tangent suite](https://github.com/tangent-to). GPL-3.0, like
[mc](https://github.com/tangent-to/mc) and [ds](https://github.com/tangent-to/ds).
