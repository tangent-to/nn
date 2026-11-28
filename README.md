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
per variable; `gru(units)` and `lstm(units)` over sequences; `lambda(fn)`,
the escape hatch, a function of the input Var in grad ops. A layer applied
twice shares its weights.

**Losses.** `mse`, `mae`, `huber(delta)`, and the likelihood losses over
proba's densities: `gaussianNLL` on a `[mean, log sd]` output, `studentTNLL({
nu })` for robust regression, `poissonNLL` on a log-rate for counts,
`binaryCrossEntropy` on a logit. Every loss takes `(yPred, yTrue, w)`, a
weight per row: `sampleWeight` in `fit` is how a missing target is left out.

**`fit`.** Asynchronous, yielding every epoch (`fitSync` for a synchronous caller); `adam`, `sgd`, `momentum`,
`rmsprop` by mini-batch, or `lbfgs` on the full batch with the tape's exact
gradient, which on a few hundred rows is the right tool. `normalizeY`,
`validationSplit` or `validationData`, `metrics`, `clipNorm`, an
`AbortSignal`, `earlyStopping` that restores the best weights, a learning-rate
schedule, and a non-finite loss that says what usually causes it.

**Around the model.** `clone()` for a cross-validation fold or a bootstrap
refit; `ensemble(model, X, y, { members })`; `checkGradients(model, X, y)`
for whoever writes a loss or a lambda layer; `summary()`; `toJSON` and
`fromJSON`.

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

The model's output is one vector per row: end a stack with a recurrent layer
that returns its last step. A GRU of 64 units over 100 steps of 10 features
trains at about 8 seconds per thousand sequences, on one core.

The design note, [`docs/DESIGN-0.1.md`](docs/DESIGN-0.1.md), records why
this is a package of its own, what it borrows from the rest of the suite, the
two grad releases it depends on, and the order of work.

## Where it stops

Dense and recurrent networks with one vector output per row. Targets per
step (sequence to sequence), bidirectional and stateful recurrent layers,
convolutions, normalization layers, embeddings and a multiclass softmax are
not there yet; grad 0.4 has the operations they need. See
[`docs/DESIGN-0.2.md`](docs/DESIGN-0.2.md). No GPU. Monte Carlo dropout's intervals are not calibrated on their
own; the model reports the epistemic and aleatoric parts so a conformal
factor from held-out residuals can be applied, and `ensemble` is the better
default when five fits are affordable.

Part of the [tangent suite](https://github.com/tangent-to). GPL-3.0, like
[mc](https://github.com/tangent-to/mc) and [ds](https://github.com/tangent-to/ds).
