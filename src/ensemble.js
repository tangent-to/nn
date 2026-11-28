/**
 * Deep ensembles: `m` clones with different seeds, fitted on the same data,
 * predicting their mean and spread. Better calibrated than Monte Carlo
 * dropout when `m` fits are affordable (Lakshminarayanan, Pritzel and
 * Blundell, 2017); a loop, exposed so the better default is one call away.
 */

/**
 * @param {import('./model.js').Model} model - the template; it is not trained itself
 * @param {number[][]} X
 * @param {number[]|number[][]} y
 * @param {Object} [options]
 * @param {number} [options.members=5]
 * @param {number[]} [options.seeds] - one per member; drawn from the template's rng otherwise
 * @param {Object} [options.fit] - options passed to each member's `fit`
 * @returns {Promise<{ members: import('./model.js').Model[], predict: Function }>}
 */
export async function ensemble(model, X, y, { members = 5, seeds, fit = {} } = {}) {
  if (model.sequenceOutput) throw new Error('ensemble: a model with targets per step is not supported in this version');
  const list = [];
  for (let k = 0; k < members; k++) {
    const member = model.clone({ seed: seeds ? seeds[k] : undefined });
    await member.fit(X, y, fit);
    list.push(member);
  }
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
