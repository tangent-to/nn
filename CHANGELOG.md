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
- `predict(X, { batchSize })`, 128 rows at a time by default. The values do
  not depend on it, Monte Carlo draws included.

### Changed
- Requires grad 0.4.
- A model whose graph has a sequence, or a recurrent layer, is written as
  `nn/2`; `fromJSON` reads `nn/1` and `nn/2`, and every other model is still
  written as `nn/1`, which nn 0.1 reads. A format newer than the reader is
  refused by name.
- A model's output must be one vector per row, and says so when it is not.
- `model.targetFeed` takes the inputs as the new `model.inputFeed` returns
  them, `{ X, mask? }`, instead of the `X` tensor alone.

### Validation
- Ten stacks (GRU, LSTM, stacked, mixed, a dense head, equal and ragged
  lengths, up to 12 steps) as one padded batch against PyTorch (outputs and
  autograd gradients, each sequence run alone) and base R (outputs), in
  float64, to 1e-12; `npm run references` regenerates the fixtures. Outputs
  of a sequence alone and in a padded batch are bit for bit the same, and
  the batch's gradient is the sum of each sequence's alone.
- Models saved by nn 0.1.2 reload with the same predictions and summary.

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
