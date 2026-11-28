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
  Object.assign(named((yPred, yTrue, w) => {
    const r = abs(sub(yPred, yTrue));
    const a = minimum(r, delta);
    return weightedMean(add(mul(0.5, square(a)), mul(delta, sub(r, a))), w);
  }, 'huber', 'mean', (m) => m), { lossArgs: [delta] });
huber.lossName = 'huber';
huber.defaultArgs = [1];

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
  Object.assign(named((yPred, yTrue, w) => {
    const mu = column(yPred, 0);
    const sigma = exp(column(yPred, 1));
    return weightedMean(neg(studentT.logDensity(yTrue, { nu, mu, sigma })), w);
  }, 'studentTNLL', 'gaussian', () => 2), { lossArgs: [{ nu }] });
studentTNLL.lossName = 'studentTNLL';
studentTNLL.defaultArgs = [{ nu: 4 }];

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

const registered = new Map();

/**
 * Register a custom loss under a name, so a model using it saves the name
 * and reloads with it, and a worker that registered it too (a `setup`
 * module of `fitMany`) can train it. `loss` is `(yPred, yTrue, w) => Var`;
 * its `head` and `outputs`, if set, say how the outputs read, as for the
 * built-in losses. Use the loss by name (`loss: 'myLoss'`) or pass the
 * function itself.
 * @param {string} name
 * @param {Function} loss
 */
export function registerLoss(name, loss) {
  if (typeof name !== 'string' || !name || typeof loss !== 'function') throw new Error('registerLoss(name, loss)');
  if (name in losses) throw new Error(`registerLoss: "${name}" is a built-in loss`);
  loss.lossName = name;
  // Every output column predicts its target unless the loss says otherwise.
  loss.head ??= 'mean';
  loss.outputs ??= (m) => m;
  registered.set(name, loss);
}

/**
 * The loss a name (and, for the parameterized ones, its arguments) stands
 * for: a built-in or a registered loss.
 * @private
 */
export function lossByName(name, args) {
  const found = losses[name] ?? registered.get(name);
  if (!found) {
    throw new Error(`unknown loss "${name}"; one of ${Object.keys(losses).join(', ')}, or a loss registered with nn.registerLoss`);
  }
  if (registered.has(name)) return found;
  // A factory (huber, studentTNLL) is called, with the saved arguments if any.
  return found.lossName === name && found.head ? found : found(...(args ?? []));
}

/** The arguments to save for a loss, or null for none or the defaults. @private */
export function savedLossArgs(loss) {
  const factory = losses[loss.lossName];
  if (!loss.lossArgs || !factory?.defaultArgs) return null;
  return JSON.stringify(loss.lossArgs) === JSON.stringify(factory.defaultArgs) ? null : loss.lossArgs;
}

/** Losses nn 0.1 knows, so a model with another is written as nn/2. */
export const NN1_LOSSES = new Set(['mse', 'mae', 'huber', 'gaussianNLL', 'studentTNLL', 'poissonNLL', 'binaryCrossEntropy']);
