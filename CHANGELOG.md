# Changelog

Notable changes to `@tangent.to/nn`.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
