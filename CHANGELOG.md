# Changelog

Notable changes to `@tangent.to/nn`.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Sequences.** `nn.input([steps, features])` declares a sequence per row;
  `steps` may be `null` for sequences of any length. `fit`, `predict`,
  `evaluate` and `checkGradients` take each row as an array of steps.
  Sequences of unequal length are padded at the end of the batch, with a mask
  the recurrent layers read, so a sequence predicts the same alone as inside
  a batch.
- **`nn.gru(units)` and `nn.lstm(units)`**, with `returnSequences` to stack
  them. PyTorch's equations and gate order, Keras's initialization
  (orthogonal recurrent weights, the LSTM's forget bias at 1).
- `dense`, `slice`, `concat`, `add` and `dropout` work on sequences, on the
  last axis: a `dense` layer applies at every step.
- `predict(X, { batchSize })`, 128 rows at a time by default, fewer for
  sequences so that a chunk holds at most 4096 steps (40 sequences of 100).
  The values do not depend on it, Monte Carlo draws included.
- **`nn.sequential([nn.input(shape), ...layers], options)`**: the functional
  model of a plain stack, with the same summary and the same saved form.
  `nn.flatten()` turns a sequence of fixed length into a vector.
- **Training checkpoints.** `fit(X, y, { onCheckpoint, checkpointEvery })`
  hands over the run's state as JSON data; `fit(X, y, { resume })` continues
  from it to the weights and history the uninterrupted run reaches, bit for
  bit, and refuses other data or settings. `earlyStopping` and
  `modelCheckpoint` carry their state; a custom callback does with
  `getState` and `setState`.
- **Custom layers reload**: `nn.registerLayer(type, fromConfig)`.
- **Multiclass classification**: the `crossEntropy` loss on one logit per
  class, from class labels or probability rows, with sample weights and
  missing labels as for regression; `predict` returns class probabilities,
  Monte Carlo included, and `predictGradient` their gradients. A `softmax`
  activation (on the last axis) for other uses; on the last layer under
  `crossEntropy` it is refused, the loss taking logits.
- **`nn.layerNorm()`**, PyTorch's layer normalization, per row or per step.
- **Targets at every step**: a model whose output keeps the time axis takes
  one target per real step (`y[i]` as long as sequence `i`), with a weight
  per sequence or per step; padded steps carry no weight. `predict` returns
  one prediction per real step, Monte Carlo included.
- **Transformers**: `nn.multiHeadAttention(heads)` (PyTorch's
  `MultiheadAttention`, self-attention, padded keys masked out),
  `nn.transformerEncoder({ heads, ffDim, activation, normFirst, dropout })`
  (PyTorch's `TransformerEncoderLayer`, post- or pre-norm, dropout at its three
  places), `nn.positionalEncoding()` (sinusoidal) and `nn.globalPool({ mode })`
  (mean or max over the real steps).
- **`nn.bidirectional(nn.gru(H))`**, PyTorch's bidirectional layer: each
  sequence also read backward within its own length, with separate weights,
  the two joined on the last axis.
- **`nn.embedding(vocabulary, dim)`**: learned vectors for integer codes, for
  a categorical column (`nn.slice` it out) or a sequence of tokens.
- `evaluate(X, y, { metrics })` returns `{ loss, ...metrics }`, as `fit`
  logs them for validation data.
- Shape errors name the layer: its given name, its position in a
  `sequential`, and, when a layer computes another shape than it declared,
  both shapes.
- **`nn.fitMany(jobs, { workers })`** fits independent models (ensemble
  members, cross-validation folds) in parallel workers, each in place and
  bit for bit as `fit` would in the calling thread. Node, Deno and browsers,
  from the main thread or inside a worker, with nn from a CDN, a file or
  `node_modules`. `ensemble` takes `workers` too. Callbacks, `onEpochEnd`,
  metrics and `onCheckpoint` run in the calling thread at the moment the
  fit reaches them, and what they change goes back; an abort is relayed;
  custom layers, lambdas and losses reach the workers through `setup`
  modules, which may export a function taking the worker's `{ nn, grad }`,
  or through a worker of the application's own (`createWorker`). Jobs that
  share a model, a callback, an `onEpochEnd` or an `onCheckpoint` fit one
  after another, in their order, as in one thread. A bundled application
  needs no option: Vite, webpack and Parcel build nn's worker
  (`npm run test:bundlers` checks Vite and webpack).
- `nn.grad`: the grad nn computes with, for custom layers and losses.
- `ensemble(..., { fit })` takes a function of the member's index.
- `nn.registerLoss(name, loss)`: a custom loss saved by name, reloadable,
  and usable in workers.

### Changed
- Requires grad 0.4.
- `dist/index.js` is no longer minified, so that bundlers keep the comments
  telling them to leave its dynamic imports alone.
- A model whose graph has a sequence, or a recurrent layer, is written as
  `nn/2`; `fromJSON` reads `nn/1` and `nn/2`, and every other model is still
  written as `nn/1`, which nn 0.1 reads. A format newer than the reader is
  refused by name.
- A model's output must be one vector per row, and says so when it is not.
- `model.targetFeed` takes the inputs as the new `model.inputFeed` returns
  them, `{ X, mask? }`, instead of the `X` tensor alone.

### Fixed
- An `ensemble` given `earlyStopping` or `modelCheckpoint` shared one
  instance across its members: a member started with the previous one's
  best loss, and could have its weights restored to that member's. Each
  member now gets its own.
- A lambda layer saved its function's `name`, which a minifier renames, so
  a bundled application's model did not reload; it saves the name the
  function was registered under.
- A model trained with `huber(delta)` or `studentTNLL({ nu })` reloaded with
  the default delta or nu: the loss's arguments were not saved. They are
  now, in the `nn/2` format, so nn 0.1 refuses such a file instead of
  misreading it.
- A custom loss given as a plain function had no `head` and failed in
  `fit`; it now reads every output column as a prediction of its target,
  like `mse`, unless it says otherwise.

### Validation
- Ten stacks (GRU, LSTM, stacked, mixed, a dense head, equal and ragged
  lengths, up to 12 steps) as one padded batch against PyTorch (outputs and
  autograd gradients, each sequence run alone) and base R (outputs), in
  float64, to 1e-12; `npm run references` regenerates the fixtures. Outputs
  of a sequence alone and in a padded batch are bit for bit the same, and
  the batch's gradient is the sum of each sequence's alone.
- Models saved by nn 0.1.2 reload with the same predictions and summary.
- Bidirectional GRU and LSTM (last step, every step, stacked) and two
  training objectives with targets per step (MSE, cross-entropy) against
  PyTorch and base R, each sequence run alone, to 1e-12.
- Attention (one, two and three heads), encoder blocks (post-norm, pre-norm
  with GELU, stacked with positional encoding and pooling) against PyTorch
  and base R, each sequence alone, to 1e-12; padded and alone bit for bit.
  Six deliberate mutations (no scaling, no key mask, heads split on the
  wrong axis, norms swapped, sin and cos swapped, pooling over padding) each
  fail tests.
- Softmax, cross-entropy (labels, probability rows, weights, logits near
  1000), layer normalization and embeddings against PyTorch (values and
  gradients) and base R (values), to 1e-12; an ill-conditioned layer norm
  (mean 1000, spread 0.001) to 1e-8, where the references themselves differ.
- A run interrupted and resumed through a JSON checkpoint ends with the same
  weights and history as the uninterrupted run, for Adam with dropout, a
  validation split, early stopping and a learning-rate schedule; for L-BFGS;
  and for a GRU over ragged sequences. Leaving out any one piece of the saved
  state (generator, moments, order, rate, callbacks, data check) fails a test.

### Development
- A standing benchmark suite, `npm run bench` (bench/README.md): tabular
  regression and classification, L-BFGS, GRU, LSTM, a bidirectional GRU and
  a transformer, each timed for training, prediction and one-row latency,
  with its peak memory and a fingerprint of its numbers checked against
  `bench/baseline.json`. `npm run bench:profile` shows where a workload's
  time goes; `--local` runs both on the sibling checkouts of grad, opt and
  proba.

## [0.1.2] - 2026-11-27

### Fixed

- Monte Carlo dropout computes prediction means and spread from decoded
  Bernoulli probabilities and Poisson rates.
- Missing targets are handled identically by `fit` and `evaluate`: non-finite
  targets with positive weights throw, zero-weighted non-finite targets are
  masked to zero, and zero-total-weight minibatches are skipped cleanly.

### Added
- `model.fitSync(X, y, options)`: the training loop without yielding to the
  event loop, for a caller whose contract is synchronous, an estimator in a
  ds `Pipeline` being the case. Same history, same result for the same seed.
- The package: symbolic tensors and layers (`input`, `dense`, `concat`,
  `slice`, `add`, `lambda`, `dropout`, `concreteDropout`), `model` with
  `fit`, `predict`, `predictGradient`, `evaluate`, `clone`, `getParams`,
  `setParams`, `summary`, `toJSON` and `fromJSON`; `ensemble`;
  `checkGradients`; the losses `mse`, `mae`, `huber`, `gaussianNLL`,
  `studentTNLL`, `poissonNLL`, `binaryCrossEntropy`; the callbacks
  `earlyStopping`, `learningRateScheduler`, `modelCheckpoint`. The design
  note is `docs/DESIGN-0.1.md`.
- Requires `@tangent.to/grad` 0.3.1 (matrix `concat` along an axis),
  `@tangent.to/opt` 0.2 and `@tangent.to/proba` 0.2.
