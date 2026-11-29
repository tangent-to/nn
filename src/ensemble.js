/**
 * Deep ensembles: `m` clones with different seeds, fitted on the same data,
 * predicting their mean and spread. Better calibrated than Monte Carlo
 * dropout when `m` fits are affordable (Lakshminarayanan, Pritzel and
 * Blundell, 2017); a loop, exposed so the better default is one call away.
 */

import { fitMany, freshCallback } from './parallel.js';

/**
 * A deep ensemble: `members` clones of `model` with different seeds, each
 * fitted on `(X, y)`, predicting their mean and spread. Better calibrated
 * than Monte Carlo dropout when the fits are affordable.
 *
 * @param {import('./model.js').Model} model - the template; it is not trained itself
 * @param {number[]|number[][]|number[][][]} X - as for `fit`
 * @param {number[]|number[][]|number[][][]} y
 * @param {Object} [options]
 * @param {number} [options.members=5]
 * @param {number[]} [options.seeds] - one per member; drawn from the template's rng otherwise
 * @param {Object|((member: number) => Object)} [options.fit={}] - each member's `fit` options, or a
 *   function of the member's index returning them. Each member gets its own
 *   `earlyStopping` and `modelCheckpoint`, made like the ones given; another
 *   callback, an `onEpochEnd` or an `onCheckpoint` given once is shared by
 *   the members, which then fit one after another (see `fitMany`): a
 *   function `fit` gives each its own.
 * @param {number|'auto'} [options.workers=1] - fit the members in this many workers
 *   (see `fitMany`); the members are the same either way
 * @param {string|URL|Array<string|URL>} [options.setup] - see `fitMany`
 * @param {() => (Worker|Promise<Worker>)} [options.createWorker] - see `fitMany`
 * @param {string|URL} [options.workerModule] - see `fitMany`
 * @returns {Promise<{ members: import('./model.js').Model[], predict: (X: number[]|number[][]|number[][][]) => { mean: any[], std: any[], epistemic: any[], aleatoric: any[] } }>}
 *   the fitted members, and `predict(X)`: the members' mean, the spread of
 *   their means (epistemic), a Gaussian head's noise averaged in variance
 *   (aleatoric, else 0), and `std = √(epistemic² + aleatoric²)`, each shaped
 *   as `model.predict(X)`
 * @example
 * const { members, predict } = await nn.ensemble(model, X, y, { members: 5, fit: { epochs: 100 } });
 * const { mean, std } = predict(Xnew);
 */
export async function ensemble(model, X, y, { members = 5, seeds, fit = {}, workers = 1, setup, createWorker, workerModule } = {}) {
  if (model.sequenceOutput) throw new Error('ensemble: a model with targets per step is not supported in this version');
  // Every clone first, in order, so the seeds drawn from the template are
  // the ones a member-by-member loop draws.
  const list = Array.from({ length: members }, (_, k) => model.clone({ seed: seeds ? seeds[k] : undefined }));
  const optionsOf = (k) => {
    const o = typeof fit === 'function' ? fit(k) : fit;
    return o.callbacks ? { ...o, callbacks: o.callbacks.map(freshCallback) } : o;
  };
  await fitMany(list.map((member, k) => ({ model: member, X, y, options: optionsOf(k) })), { workers, setup, createWorker, workerModule });
  return {
    members: list,
    /**
     * `{ mean, std, epistemic, aleatoric }` across members: the spread of the
     * members' means is the epistemic part; a Gaussian head's noise, averaged
     * in variance, the aleatoric part.
     */
    predict(Xnew) {
      const outs = list.map((m) => (m.loss.head === 'gaussian' ? m.predict(Xnew, { returnStd: true }) : { mean: m.predict(Xnew) }));
      const n = Xnew.length;
      const single = !Array.isArray(outs[0].mean[0]);
      const at = (o, i, j) => (single ? o.mean[i] : o.mean[i][j]);
      const width = single ? 1 : outs[0].mean[0].length;
      const stat = (f) => {
        const rows = Array.from({ length: n }, (_, i) => Array.from({ length: width }, (_, j) => f(i, j)));
        return single ? rows.map((r) => r[0]) : rows;
      };
      const mean = stat((i, j) => outs.reduce((a, o) => a + at(o, i, j), 0) / members);
      const epistemic = stat((i, j) => {
        const mu = outs.reduce((a, o) => a + at(o, i, j), 0) / members;
        return Math.sqrt(outs.reduce((a, o) => a + (at(o, i, j) - mu) ** 2, 0) / members);
      });
      const aleatoric = stat((i) => (outs[0].std ? Math.sqrt(outs.reduce((a, o) => a + o.std[i] ** 2, 0) / members) : 0));
      const std = stat((i, j) => {
        const e = single ? epistemic[i] : epistemic[i][j];
        const a = single ? aleatoric[i] : 0;
        return Math.sqrt(e * e + a * a);
      });
      return { mean, std, epistemic, aleatoric };
    },
  };
}
