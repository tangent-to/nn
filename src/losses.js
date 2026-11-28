/**
 * Losses: `(yPred, yTrue, w) => Var`, a weighted mean over rows of a
 * per-observation term. `yPred` is the network's output, `[n, k]`; `yTrue`
 * the targets, `[n, m]`; `w` the sample weights tiled to `[n, m]`, so a row
 * with a missing target contributes nothing and the mean is over what is
 * observed.
 *
 * The likelihood losses are proba's `logDensity`, negated: the same formulas
 * mc samples with. Each loss carries a `head`, which says how the output
 * columns read: `mean` (every column is a prediction of the matching target),
 * `gaussian` (`[mean, log sd]` for one target), `logRate` (one column, a
 * Poisson log-rate), `logit` (one column, a Bernoulli logit), `softmax`
 * (one column per class, the logits). `normalizeY` and `predict` use it to
 * put the outputs back on the target's scale.
 */

import { add, div, exp, max, maximum, minimum, mul, neg, slice, sub, sum, square, log } from '@tangent.to/grad';
import { normal, poisson, studentT } from '@tangent.to/proba';

/** Σ (L ⊙ w) / Σ w, so a zero-weighted row is neither counted nor averaged. */
export const weightedMean = (L, w) => div(sum(mul(L, w)), sum(w));

const column = (m, j) => slice(m, [0, j], [m.shape[0], 1]);
const abs = (r) => maximum(r, neg(r));

const named = (fn, lossName, head, outputs) => Object.assign(fn, { lossName, head, outputs });

/** Mean squared error. */
export const mse = named((yPred, yTrue, w) => weightedMean(square(sub(yPred, yTrue)), w), 'mse', 'mean', (m) => m);

/** Mean absolute error; `abs` is `maximum(r, -r)`, grad having no kernel for it. */
export const mae = named((yPred, yTrue, w) => weightedMean(abs(sub(yPred, yTrue)), w), 'mae', 'mean', (m) => m);

/** Huber: quadratic within `delta`, linear beyond. */
export const huber = (delta = 1) =>
  named((yPred, yTrue, w) => {
    const r = abs(sub(yPred, yTrue));
    const a = minimum(r, delta);
    return weightedMean(add(mul(0.5, square(a)), mul(delta, sub(r, a))), w);
  }, 'huber', 'mean', (m) => m);
huber.lossName = 'huber';

/**
 * Gaussian negative log-likelihood on an output `[mean, log sd]`: the
 * heteroscedastic head, whose second column learns the noise.
 */
export const gaussianNLL = named((yPred, yTrue, w) => {
  const mu = column(yPred, 0);
  const sigma = exp(column(yPred, 1));
  return weightedMean(neg(normal.logDensity(yTrue, { mu, sigma })), w);
}, 'gaussianNLL', 'gaussian', () => 2);

/**
 * Student-t negative log-likelihood on `[mean, log sd]` with fixed degrees
 * of freedom: the robust regression head, where an outlying row pulls the
 * mean less than under a Gaussian.
 */
export const studentTNLL = ({ nu = 4 } = {}) =>
  named((yPred, yTrue, w) => {
    const mu = column(yPred, 0);
    const sigma = exp(column(yPred, 1));
    return weightedMean(neg(studentT.logDensity(yTrue, { nu, mu, sigma })), w);
  }, 'studentTNLL', 'gaussian', () => 2);
studentTNLL.lossName = 'studentTNLL';

/** Poisson negative log-likelihood on a log-rate output, for counts. */
export const poissonNLL = named((yPred, yTrue, w) =>
  weightedMean(neg(poisson.logDensity(yTrue, { lambda: exp(yPred) })), w), 'poissonNLL', 'logRate', () => 1);

/**
 * Binary cross-entropy on a logit output, in the stable form
 * `softplus(z) - y z`, which is `-log Bernoulli(y | sigmoid(z))` without ever
 * forming the probability.
 */
export const binaryCrossEntropy = named((yPred, yTrue, w) =>
  weightedMean(sub(log(add(1, exp(yPred))), mul(yTrue, yPred)), w), 'binaryCrossEntropy', 'logit', () => 1);

/** log softmax on the last axis, `z − max − log Σ exp(z − max)`. */
export function logSoftmax(z) {
  const axis = z.shape.length - 1;
  const shifted = sub(z, max(z, { axis, keepDims: true }));
  return sub(shifted, log(sum(exp(shifted), { axis, keepDims: true })));
}

/**
 * Cross-entropy on logits, one output column per class: `−Σ_k y_k log
 * softmax(z)_k` per row, weighted by the row's sample weight. The targets are
 * class labels `0 … K−1` (one per row), which `fit` turns into one-hot rows,
 * or rows of `K` probabilities. `predict` returns the class probabilities.
 */
export const crossEntropy = named((yPred, yTrue, w) => {
  const axis = yPred.shape.length - 1;
  const perRow = neg(sum(mul(yTrue, logSoftmax(yPred)), { axis, keepDims: true }));
  return weightedMean(perRow, slice(w, w.shape.map(() => 0), [...w.shape.slice(0, -1), 1]));
}, 'crossEntropy', 'softmax', (m) => m);

/** The built-in losses by name, for `fromJSON`. */
export const losses = { mse, mae, huber, gaussianNLL, studentTNLL, poissonNLL, binaryCrossEntropy, crossEntropy };

/** Losses nn 0.1 knows, so a model with another is written as nn/2. */
export const NN1_LOSSES = new Set(['mse', 'mae', 'huber', 'gaussianNLL', 'studentTNLL', 'poissonNLL', 'binaryCrossEntropy']);
