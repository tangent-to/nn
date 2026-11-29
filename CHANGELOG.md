# Changelog

Notable changes to `@tangent.to/nn`.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Type definitions, generated from the JSDoc.
- `help(name)` returns an export's documentation, for notebooks and coding
  assistants; `llms.txt` and `llms-full.txt` ship with the package.
- Sequences: `nn.input([steps, features])`, `steps` may be `null`. `fit`,
  `predict`, `evaluate` and `checkGradients` take each row as an array of steps.
  Unequal lengths are padded and masked; a sequence predicts the same alone as in a batch.
- `nn.gru(units)` and `nn.lstm(units)`, with `returnSequences`: PyTorch's
  equations, Keras's initialization.
- `nn.bidirectional(layer)`, PyTorch's bidirectional layer.
- `dense`, `slice`, `concat`, `add` and `dropout` work on sequences, on the last axis.
- Targets at every step for a model whose output keeps the time axis, with a
  weight per sequence or per step (padded steps carry none); `predict` returns
  one prediction per real step, Monte Carlo included.
- Transformers: `nn.multiHeadAttention(heads)`, `nn.transformerEncoder({ heads,
  ffDim, activation, normFirst, dropout })` (PyTorch's), `nn.positionalEncoding()`
  and `nn.globalPool({ mode })` (mean or max).
- `nn.layerNorm()` and `nn.embedding(vocabulary, dim)`.
- `nn.conv1d(filters, kernelSize, { stride, padding, dilation, activation, useBias, init })`,
  `nn.maxPool1d(size, { stride })` and `nn.avgPool1d(size, { stride })`: PyTorch's
  on a sequence, dense's initialization; `'same'` padding on sequences of any length.
- `nn.fourierFeatures(m, { scale, learnable, seed })`: random Fourier features,
  `B` drawn from the model's generator, saved, fixed unless `learnable`.
- Multiclass classification: the `crossEntropy` loss on logits, from labels or
  probability rows, with sample weights and missing labels; `predict` returns
  probabilities (Monte Carlo included), `predictGradient` their gradients.
  A `softmax` activation, refused on the last layer under `crossEntropy`.
- `nn.sequential([nn.input(shape), ...layers], options)` and `nn.flatten()`.
- `predict(X, { batchSize })`: 128 rows by default, at most 4096 steps per
  chunk for sequences; results do not depend on it.
- `evaluate(X, y, { metrics })` returns `{ loss, ...metrics }`.
- Training checkpoints: `fit(X, y, { onCheckpoint, checkpointEvery })` and
  `fit(X, y, { resume })`, which reaches the uninterrupted run's weights and
  history and refuses other data or settings. Custom callbacks carry state with
  `getState` and `setState`.
- `nn.registerLayer(type, fromConfig)` so custom layers reload;
  `nn.registerLoss(name, loss)` for a custom loss saved by name and usable in workers.
- `nn.fitMany(jobs, { workers, setup, createWorker })`: independent fits in
  parallel workers, identical to fitting in one thread; Node, Deno and
  browsers, main thread or worker, nn from a CDN, a file or `node_modules`.
  Callbacks, `onEpochEnd`, metrics and `onCheckpoint` run in the calling
  thread and their changes go back; an abort is relayed. Jobs sharing a model
  or callback run in order. Custom code reaches workers through `setup`
  modules (a default export receives `{ nn, grad }`) or `createWorker` with
  `nn.serveWorker()`. Vite and webpack build nn's worker without options
  (`npm run test:bundlers`).
- `fit(X, y, { workers })`: one model trained data-parallel, each batch's gradient
  computed by workers on shards of its rows; not in `fitSync` or with L-BFGS.
- `ensemble` takes `workers`, `setup` and `createWorker`, and `fit` as a
  function of the member's index.
- `nn.grad`: the grad nn computes with, for custom layers and losses.
- Shape errors name the layer and, when a layer computes another shape than
  it declared, both shapes.
- Type definitions, generated from the JSDoc.
- `help(name)` returns an export's documentation, for notebooks and coding
  assistants; `llms.txt` and `llms-full.txt` ship with the package.

### Changed
- Requires grad 0.4.
- `dist/index.js` is no longer minified, so bundlers keep its comments on
  dynamic imports.
- Models with sequences or recurrent layers save as `nn/2`; others still save
  as `nn/1`, which nn 0.1 reads. `fromJSON` reads both and refuses a newer
  format by name.
- A model's output must be one vector per row (or per step), and says so otherwise.
- `model.targetFeed` takes `{ X, mask? }`, as `model.inputFeed` returns it,
  instead of the `X` tensor.

### Fixed
- A dense or conv1d layer with a function as its activation saved without
  it, and reloaded (or trained in a worker) as linear. The function is now
  saved by the name `registerLambda` gave it, and `toJSON` refuses an
  unregistered one.
- `fit` with both `validationSplit` and `validationData` held the split rows
  out of training and validated on `validationData`: it now refuses the pair.
  `metrics` without validation rows filled the history with `undefined`: also
  refused.
- `ensemble` shared one `earlyStopping` or `modelCheckpoint` across members;
  each member now gets its own.
- A lambda layer saved its function's `name`, which minifiers rename; it now
  saves its registered name.
- `huber(delta)` and `studentTNLL({ nu })` reloaded with default arguments;
  the arguments are now saved (in `nn/2`, which nn 0.1 refuses).
- A custom loss given as a plain function failed in `fit`; it now treats each
  output column as a prediction of its target, like `mse`.

### Validation
- GRU, LSTM, bidirectional, attention, encoder blocks, softmax,
  cross-entropy, layer normalization, embeddings, conv1d, pooling and Fourier
  features against PyTorch and base R
  in float64, to 1e-12 (an ill-conditioned layer norm to 1e-8);
  `npm run references` regenerates the fixtures.
- A sequence gives bit-for-bit the same output alone and in a padded batch;
  the batch's gradient is the sum of each sequence's.
- Six deliberate attention mutations each fail tests.
- Models saved by nn 0.1.2 reload with the same predictions.
- A data-parallel fit is reproducible bit for bit and within 3e-16 of one thread
  (dense, GRU, dropout, cross-entropy with weights) after five epochs.
- A resumed run matches the uninterrupted one for Adam, L-BFGS and a GRU on
  ragged sequences; leaving out any piece of the saved state fails a test.

### Development
- `npm run bench`: timed workloads (dense, L-BFGS, recurrent, transformer)
  checked against `bench/baseline.json`; `npm run bench:profile` shows where
  time goes (see `bench/README.md`).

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
