/**
 * The runtime check: the same fits in this thread and in workers, compared
 * bit for bit. `check(nn)` takes nn as the runtime loaded it, so the workers
 * import nn the way an application would (a file, node_modules, a URL on
 * another origin). Used by tests/runtimes/runtime.mjs (Node, Deno) and browsers.mjs.
 *
 * @returns {Promise<{ ok: boolean, report: string }>}
 */
export async function check(nn) {
  let s = 29;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  const X = Array.from({ length: 80 }, () => [u(), u(), u()]);
  const y = X.map(([a, b, c]) => Math.sin(2 * a) + b * c);
  const seqs = Array.from({ length: 16 }, (_, i) => Array.from({ length: 2 + (i % 4) }, () => [u(), u()]));
  const ySeq = seqs.map((q) => q.reduce((a, r) => a + r[0] - r[1], 0));
  const jobs = () => [
    { model: nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.1), nn.dense(1)], { seed: 1, normalizeY: true }), X, y, options: { epochs: 3, batchSize: 16, validationSplit: 0.25 } },
    { model: nn.sequential([nn.input([null, 2]), nn.gru(5), nn.dense(1)], { seed: 2 }), X: seqs, y: ySeq, options: { epochs: 3, batchSize: 8 } },
    { model: nn.sequential([nn.input(3), nn.dense(6, { activation: 'relu' }), nn.dense(3)], { seed: 3, loss: 'crossEntropy' }), X, y: y.map((v) => (v > 0.3 ? 2 : v > -0.3 ? 1 : 0)), options: { epochs: 3, batchSize: 16 } },
  ];
  const state = (list) => JSON.stringify(list.map((j) => [j.model.toJSON(), j.model.rng.getState()]));

  const here = jobs();
  const histHere = await nn.fitMany(here);
  const there = jobs();
  const histThere = await nn.fitMany(there, { workers: 2 });
  const same = state(there) === state(here) && JSON.stringify(histThere) === JSON.stringify(histHere);
  return {
    ok: same && histThere.workers === 2,
    report: `${same ? 'identical' : 'DIFFERENT'} models; fitted in ${histThere.workers} workers`,
  };
}
