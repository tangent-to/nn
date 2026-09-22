/**
 * `checkGradients`: the compiled training gradient against central finite
 * differences of the objective, on a handful of parameters. For whoever
 * writes a loss or a lambda layer.
 */

import { drawStochastic } from './fit.js';
import { rowsTensor } from './model.js';

/**
 * @param {import('./model.js').Model} model
 * @param {number[][]} X
 * @param {number[]|number[][]} y
 * @param {Object} [options]
 * @param {number} [options.h=1e-6]
 * @param {number} [options.perTensor=3] - coordinates checked in each parameter tensor
 * @param {number} [options.seed=1] - for the masks, held fixed across the differences
 * @returns {{ maxRelativeError: number, worst: { key: string, index: number, analytic: number, numeric: number } | null }}
 */
export function checkGradients(model, X, y, { h = 1e-6, perTensor = 3, seed = 1 } = {}) {
  const yRows = Array.isArray(y[0]) ? y : y.map((v) => [v]);
  const Xt = rowsTensor(X, model.inputShape[0], 'checkGradients');
  const n = Xt.shape[0];
  // Masks drawn once and reused, so the finite differences see one objective.
  const rng = { float: (() => { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); })() };
  const feed = {
    ...model.targetFeed(Xt, yRows, undefined, 'checkGradients'),
    ...drawStochastic(model, n, rng),
    ...(model.hasRegularizers ? { 'nn/invTauN': 1 / n } : {}),
  };
  const step = model.compiled('train');
  const { gradient } = step(model.params, feed);
  let worst = null;
  let maxErr = 0;
  for (const [key, t] of Object.entries(model.params)) {
    const count = Math.min(perTensor, t.data.length);
    for (let c = 0; c < count; c++) {
      const i = Math.floor((c + 0.5) * t.data.length / count);
      const x0 = t.data[i];
      t.data[i] = x0 + h;
      const up = step.value(model.params, feed);
      t.data[i] = x0 - h;
      const dn = step.value(model.params, feed);
      t.data[i] = x0;
      const numeric = (up - dn) / (2 * h);
      const analytic = gradient[key].data[i];
      const err = Math.abs(analytic - numeric) / (1 + Math.abs(numeric));
      if (err > maxErr) {
        maxErr = err;
        worst = { key, index: i, analytic, numeric };
      }
    }
  }
  return { maxRelativeError: maxErr, worst };
}
