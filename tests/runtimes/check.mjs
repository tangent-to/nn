/**
 * The runtime check: the same fits in this thread and in workers, compared
 * bit for bit. `check(nn, { grad, setup, register, createWorker })` takes nn and grad as
 * the runtime loaded them, so the workers import nn the way an application
 * would (a file, node_modules, a URL on another origin). Used by
 * tests/parallel.test.js, tests/runtimes/runtime.mjs (Node, Deno) and
 * tests/runtimes/browsers.mjs and tests/runtimes/bundlers.mjs.
 *
 * Compared: every model (JSON and generator state), every history, and
 * everything the calling thread's functions saw and did: the epochs and logs
 * reaching onEpochEnd and the callbacks, the weights they read, a stop, a
 * learning rate changed, weights changed at the end, the checkpoints, the
 * built-in callbacks' state, an abort, a resume, and a model with a custom
 * layer, a lambda and a custom loss registered by a setup module.
 *
 * Then data-parallel fits (`fit` with `workers: 2`): reproducible bit for
 * bit, and within rounding of the same fit in this thread.
 *
 * @returns {Promise<{ ok: boolean, report: string }>}
 */
export async function check(nn, { grad, setup, register, createWorker } = {}) {
  let s = 29;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  const X = Array.from({ length: 80 }, () => [u(), u(), u()]);
  const y = X.map(([a, b, c]) => Math.sin(2 * a) + b * c);
  const seqs = Array.from({ length: 16 }, (_, i) => Array.from({ length: 2 + (i % 4) }, () => [u(), u()]));
  const ySeq = seqs.map((q) => q.reduce((a, r) => a + r[0] - r[1], 0));
  const custom = register ? register(nn, grad) : null;
  const sumOf = (params) => Object.values(params).reduce((a, p) => a + p.data.reduce((b, v) => b + v, 0), 0);

  /** The jobs, with fresh callbacks, and what the calling thread's functions record. */
  function jobs() {
    const seen = [];
    const checkpoints = [];
    /** A callback of the caller's own: records, keeps state, stops at epoch 4. */
    const recorder = () => {
      let calls = 0;
      return {
        onEpochEnd(epoch, logs, ctx) {
          calls++;
          seen.push(['recorder', epoch, logs, sumOf(ctx.model.getParams()), ctx.optimizerOptions.learningRate]);
          if (epoch === 4) ctx.stop('the recorder stops at epoch 4');
        },
        onTrainEnd(ctx) {
          // Shrinks the weights at the end: the change must reach the worker's model.
          const p = ctx.model.getParams();
          for (const v of Object.values(p)) for (let i = 0; i < v.data.length; i++) v.data[i] *= 0.5;
          ctx.model.setParams(p);
        },
        getState: () => ({ calls }),
        setState: (st) => { calls = st.calls; },
      };
    };
    const abort = new AbortController();
    const list = [
      { model: nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.1), nn.dense(1)], { seed: 1, normalizeY: true }), X, y, options: { epochs: 3, batchSize: 16, validationSplit: 0.25 } },
      { model: nn.sequential([nn.input([null, 2]), nn.gru(5), nn.dense(1)], { seed: 2 }), X: seqs, y: ySeq, options: { epochs: 3, batchSize: 8 } },
      { model: nn.sequential([nn.input(3), nn.dense(6, { activation: 'relu' }), nn.dense(3)], { seed: 3, loss: 'crossEntropy' }), X, y: y.map((v) => (v > 0.3 ? 2 : v > -0.3 ? 1 : 0)), options: { epochs: 3, batchSize: 16 } },
      {
        model: nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dense(1)], { seed: 4 }),
        X, y,
        options: {
          epochs: 8, batchSize: 16, validationSplit: 0.25, checkpointEvery: 2,
          metrics: { mae: (t, p) => t.reduce((a, v, i) => a + Math.abs(v - p[i]), 0) / t.length },
          // The recorder last, so its change to the weights at the end is not undone by earlyStopping's restore.
          callbacks: [nn.callbacks.earlyStopping({ patience: 50 }), nn.callbacks.modelCheckpoint(), nn.callbacks.learningRateScheduler((e, lr) => lr * 0.9), recorder()],
          onEpochEnd: (epoch, logs, ctx) => {
            seen.push(['onEpochEnd', epoch, logs]);
            ctx.optimizerOptions.learningRate *= 1.05;
          },
          onCheckpoint: (c, epoch) => checkpoints.push([epoch, JSON.stringify(c)]),
        },
      },
      {
        model: nn.sequential([nn.input(3), nn.dense(4), nn.dense(1)], { seed: 5 }),
        X, y,
        options: { epochs: 6, batchSize: 16, signal: abort.signal, onEpochEnd: (epoch) => { if (epoch === 1) abort.abort(); } },
      },
    ];
    if (custom) {
      list.push({
        model: nn.sequential([nn.input(3), new custom.Scale({ init: 0.5 }), nn.lambda(custom.double), nn.dense(4, { activation: 'tanh' }), nn.dense(1)], { seed: 6, loss: 'quartic' }),
        X, y, options: { epochs: 3, batchSize: 16 },
      });
    }
    return { list, seen, checkpoints };
  }
  const state = (list) => JSON.stringify(list.map((j) => [j.model.toJSON(), j.model.rng.getState()]));
  const builtIns = (list) => JSON.stringify(list.map((j) => (j.options.callbacks ?? []).map((cb) => (cb.getState ? cb.getState() : null))),
    (_, v) => (v instanceof Float64Array ? Array.from(v) : v === Infinity ? 'Infinity' : v));

  const run = async (workers) => {
    const r = jobs();
    const histories = await nn.fitMany(r.list, { workers, setup, createWorker });
    // A resume, from the relayed run's checkpoint after epoch 4, with fresh callbacks.
    const again = jobs().list[3];
    const from = JSON.parse(r.checkpoints.find(([e]) => e === 3)[1]);
    const resumed = await nn.fitMany([{ ...again, options: { ...again.options, resume: from } }, jobs().list[0]], { workers, setup, createWorker });
    return { r, histories, again, resumed, workers: histories.workers };
  };
  const here = await run(1);
  const there = await run(2);
  const problems = [];
  if (state(there.r.list) !== state(here.r.list)) problems.push('models');
  if (JSON.stringify([...there.histories]) !== JSON.stringify([...here.histories])) problems.push('histories');
  if (JSON.stringify(there.r.seen) !== JSON.stringify(here.r.seen)) problems.push('what the callbacks saw');
  if (JSON.stringify(there.r.checkpoints) !== JSON.stringify(here.r.checkpoints)) problems.push('checkpoints');
  if (builtIns(there.r.list) !== builtIns(here.r.list)) problems.push('callback states');
  if (state([there.again]) !== state([here.again]) || JSON.stringify([...there.resumed]) !== JSON.stringify([...here.resumed])) problems.push('resume');
  const stopped = here.histories.map((h) => h.stopped);
  if (stopped[3] !== 'the recorder stops at epoch 4' || stopped[4] !== 'aborted') problems.push(`stops (${stopped})`);
  const shards = await dataParallel();
  if (shards.problem) problems.push(shards.problem);
  const ok = problems.length === 0 && there.workers === 2;
  return {
    ok,
    report: `${problems.length ? `DIFFERENT: ${problems.join(', ')}` : 'identical'} (${here.r.list.length} jobs${custom ? `, custom code by ${createWorker ? 'its own worker' : 'setup'}` : ''}, relayed callbacks, resume); fitted in ${there.workers} workers; ` +
      `data-parallel fit of ${shards.models} models in 2 workers reproducible, within ${shards.worst.toExponential(1)} of one thread`,
  };

  /** One model per case fitted with workers: 2, twice, and in this thread. */
  async function dataParallel() {
    const cases = [
      () => [nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.2), nn.dense(1)], { seed: 11, normalizeY: true }), X, y],
      () => [nn.sequential([nn.input([null, 2]), nn.gru(5), nn.dense(1)], { seed: 12 }), seqs, ySeq],
    ];
    if (custom) {
      cases.push(() => [nn.sequential([nn.input(3), new custom.Scale({ init: 0.5 }), nn.lambda(custom.double), nn.dense(4, { activation: 'tanh' }), nn.dense(1)], { seed: 13, loss: 'quartic' }), X, y]);
    }
    const options = { epochs: 3, batchSize: 16, learningRate: 0.01 };
    let worst = 0;
    for (const make of cases) {
      const [one, Xc, yc] = make();
      await one.fit(Xc, yc, options);
      const runs = [];
      for (let r = 0; r < 2; r++) {
        const [m] = make();
        const h = await m.fit(Xc, yc, { ...options, workers: 2, setup, createWorker });
        if (h.workers !== 2) return { problem: `data-parallel fit ran in ${h.workers} workers` };
        runs.push(m);
      }
      if (state([{ model: runs[0] }]) !== state([{ model: runs[1] }])) return { problem: 'data-parallel fit not reproducible' };
      const A = runs[0].getParams(), B = one.getParams();
      let d = 0, big = 0;
      for (const k of Object.keys(B)) {
        for (let i = 0; i < B[k].data.length; i++) {
          d = Math.max(d, Math.abs(A[k].data[i] - B[k].data[i]));
          big = Math.max(big, Math.abs(B[k].data[i]));
        }
      }
      worst = Math.max(worst, d / big);
      if (!(d / big < 1e-13)) return { problem: `data-parallel fit ${d / big} away from one thread` };
    }
    return { models: cases.length, worst };
  }
}
