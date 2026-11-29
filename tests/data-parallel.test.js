/**
 * Data-parallel fit: one model, each batch's gradient computed by workers on
 * contiguous shards of its rows and summed in the calling thread. The loop,
 * the generator's draws and the updates stay here, so the fit differs from a
 * one-thread fit only by the order of floating-point sums: reproducible bit
 * for bit for a given number of workers, within rounding of one thread, and
 * bit for bit the sharded sum `Σ_s W_s g_s / W` a reference computes here.
 */
import { Worker } from 'node:worker_threads';
import { describe, expect, it } from 'vitest';
import nn from '../src/index.js';
import { register } from './runtimes/custom.mjs';

const setup = new URL('./runtimes/setup.mjs', import.meta.url).href;

let s = 23;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const X = Array.from({ length: 150 }, () => [u(), u(), u()]);
const y = X.map(([a, b, c]) => Math.sin(2 * a) + b * c);
// Uneven weights and some zeros, so the shards weigh differently.
const w = X.map((_, i) => (i % 9 === 0 ? 0 : 0.25 + (i % 4)));
const labels = y.map((v) => (v > 0.3 ? 2 : v > -0.3 ? 1 : 0));
const seqs = Array.from({ length: 60 }, (_, i) => Array.from({ length: 2 + (i % 7) }, () => [u(), u()]));
const ySeq = seqs.map((q) => q.reduce((a, r) => a + r[0] * r[1], 0));
const yStep = seqs.map((q) => q.map((r, t) => r[0] - (q[t - 1]?.[1] ?? 0)));

const MODELS = {
  dense: () => ({ model: nn.sequential([nn.input(3), nn.dense(12, { activation: 'tanh' }), nn.dense(1)], { seed: 1, normalizeY: true }), X, y, options: { sampleWeight: w } }),
  'gru, ragged sequences': () => ({ model: nn.sequential([nn.input([null, 2]), nn.gru(6), nn.dense(1)], { seed: 2 }), X: seqs, y: ySeq, options: { batchSize: 16 } }),
  'bidirectional gru, a target per step': () => ({
    model: nn.sequential([nn.input([null, 2]), nn.bidirectional(nn.gru(4, { returnSequences: true })), nn.dense(1)], { seed: 3 }), X: seqs, y: yStep, options: { batchSize: 16 },
  }),
  dropout: () => ({ model: nn.sequential([nn.input(3), nn.dense(16, { activation: 'relu' }), nn.dropout(0.3), nn.dense(1)], { seed: 4 }), X, y, options: {} }),
  'crossEntropy, sample weights': () => ({
    model: nn.sequential([nn.input(3), nn.dense(10, { activation: 'relu' }), nn.dense(3)], { seed: 5, loss: 'crossEntropy' }), X, y: labels, options: { sampleWeight: w },
  }),
};
const FIT = { optimizer: 'adam', learningRate: 0.01, epochs: 5, batchSize: 32 };

/** The largest difference between two models' parameters, relative to the largest parameter. */
function distance(a, b) {
  let d = 0, m = 0;
  const A = a.getParams(), B = b.getParams();
  for (const k of Object.keys(B)) {
    for (let i = 0; i < B[k].data.length; i++) {
      d = Math.max(d, Math.abs(A[k].data[i] - B[k].data[i]));
      m = Math.max(m, Math.abs(B[k].data[i]));
    }
  }
  return d / m;
}
const json = (m) => JSON.stringify(m.toJSON());
// Observed at most 2.1e-16 after five epochs (2 and 3 workers, every model
// here); the bound leaves room for the rounding to grow on other data.
const TOL = 1e-13;

describe('fit with workers', () => {
  for (const [name, make] of Object.entries(MODELS)) {
    it(`${name}: within rounding of one thread, reproducible bit for bit`, async () => {
      const one = make();
      const h1 = await one.model.fit(one.X, one.y, { ...FIT, ...one.options });
      for (const workers of [2, 3]) {
        const runs = [make(), make()];
        const hs = [];
        for (const r of runs) hs.push(await r.model.fit(r.X, r.y, { ...FIT, ...r.options, workers }));
        expect(hs[0].workers).toBe(workers);
        expect(json(runs[1].model)).toBe(json(runs[0].model));
        expect(hs[1]).toEqual(hs[0]);
        expect(distance(runs[0].model, one.model)).toBeLessThan(TOL);
        hs[0].loss.forEach((l, i) => expect(Math.abs(l - h1.loss[i]) / Math.abs(h1.loss[i])).toBeLessThan(TOL));
        // The generator drew what it draws in one thread (the shuffles, the dropout masks).
        expect(runs[0].model.rng.getState()).toEqual(one.model.rng.getState());
        expect(runs[0].model.yStats).toEqual(one.model.yStats);
      }
    });
  }

  it('is the weighted sum of the shards\' gradients, in their order, bit for bit', async () => {
    // A reference here: plain gradient descent on three contiguous shards of
    // each batch, each shard's objective weighted by its total sample weight.
    const make = () => nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dense(2)], { seed: 7 });
    const Y = X.map(([a, b, c]) => [a * b, Math.cos(c)]);
    const n = 90, batchSize = 45, lr = 0.05;
    const ref = make();
    const step = ref.compiled('train');
    for (let epoch = 0; epoch < 2; epoch++) {
      for (let start = 0; start < n; start += batchSize) {
        const parts = [];
        for (let k = 0; k < 3; k++) {
          const a = start + Math.floor((k * batchSize) / 3), e = start + Math.floor(((k + 1) * batchSize) / 3);
          const feed = ref.targetFeed(ref.inputFeed(X.slice(a, e)), Y.slice(a, e), w.slice(a, e), 'test');
          let W = 0;
          for (const v of feed.w.data) W += v;
          parts.push({ W, gradient: step(ref.params, feed).gradient });
        }
        const total = parts.reduce((t, p) => t + p.W, 0);
        for (const k of Object.keys(ref.params)) {
          const g = new Float64Array(ref.params[k].data.length);
          for (const p of parts) for (let i = 0; i < g.length; i++) g[i] += p.W * p.gradient[k].data[i];
          for (let i = 0; i < g.length; i++) ref.params[k].data[i] -= lr * (g[i] / total);
        }
      }
    }
    const m = make();
    await m.fit(X.slice(0, n), Y.slice(0, n), { optimizer: 'sgd', learningRate: lr, epochs: 2, batchSize, shuffle: false, sampleWeight: w.slice(0, n), workers: 3 });
    expect(json(m)).toBe(json(ref));
  });

  it('workers: 1 is the one-thread fit', async () => {
    const a = MODELS.dropout(), b = MODELS.dropout();
    const ha = await a.model.fit(a.X, a.y, FIT);
    const hb = await b.model.fit(b.X, b.y, { ...FIT, workers: 1 });
    expect(json(b.model)).toBe(json(a.model));
    expect(hb).toEqual(ha);
    expect('workers' in hb).toBe(false);
  });

  it('keeps callbacks, validation, early stopping, checkpoints and a resume in this thread', async () => {
    const options = (workers, seen, checkpoints) => ({
      ...FIT, epochs: 12, validationSplit: 0.2, workers,
      callbacks: [nn.callbacks.earlyStopping({ patience: 2 }), nn.callbacks.learningRateScheduler((e, lr) => lr * 0.8)],
      onEpochEnd: (epoch, logs, ctx) => {
        seen.push(epoch);
        // Weights changed by a callback reach the workers on the next step.
        if (epoch === 1) {
          const p = ctx.model.getParams();
          for (const v of Object.values(p)) for (let i = 0; i < v.data.length; i++) v.data[i] *= 0.9;
          ctx.model.setParams(p);
        }
      },
      onCheckpoint: (c) => checkpoints.push(c),
    });
    const run = async (workers, resume) => {
      const { model } = MODELS.dense();
      const seen = [], checkpoints = [];
      const history = await model.fit(X, y, { ...options(workers, seen, checkpoints), resume });
      return { model, seen, history, checkpoints };
    };
    const one = await run(1);
    const two = await run(2);
    expect(two.seen).toEqual(one.seen);
    expect(two.history.stopped).toBe(one.history.stopped);
    expect(distance(two.model, one.model)).toBeLessThan(TOL);
    // Resumed from the parallel run's checkpoint after epoch 2, with workers again: the run it continues.
    const resumed = await run(2, JSON.parse(JSON.stringify(two.checkpoints[1])));
    expect(json(resumed.model)).toBe(json(two.model));
    expect(resumed.history).toEqual(two.history);
  });

  it('fits custom code registered by a setup module, or by a worker of the application\'s own', async () => {
    const custom = register(nn, nn.grad);
    const make = () => nn.sequential([nn.input(3), new custom.Scale({ init: 0.5 }), nn.lambda(custom.double), nn.dense(4, { activation: 'tanh' }), nn.dense(1)], { seed: 6, loss: 'quartic' });
    const here = make();
    await here.fit(X, y, FIT);
    const viaSetup = make();
    await viaSetup.fit(X, y, { ...FIT, workers: 2, setup });
    const own = make();
    await own.fit(X, y, { ...FIT, workers: 2, createWorker: () => new Worker(new URL('./runtimes/own-worker.mjs', import.meta.url)) });
    expect(json(own)).toBe(json(viaSetup));
    expect(distance(viaSetup, here)).toBeLessThan(TOL);
    await expect(make().fit(X, y, { ...FIT, workers: 2 })).rejects.toThrow(/cannot be sharded over workers: the model has a lambda layer: register it in a setup module/);
  });

  it('stops its workers at the end, on an abort and on an error', async () => {
    let started = 0, stopped = 0;
    const createWorker = () => {
      started++;
      const wk = new Worker(new URL('./runtimes/own-worker.mjs', import.meta.url));
      const terminate = wk.terminate.bind(wk);
      wk.terminate = () => { stopped++; return terminate(); };
      return wk;
    };
    const { model } = MODELS.dense();
    await model.fit(X, y, { ...FIT, epochs: 2, workers: 3, createWorker });
    expect([started, stopped]).toEqual([3, 3]);
    const abort = new AbortController();
    const h = await MODELS.dense().model.fit(X, y, { ...FIT, workers: 2, createWorker, signal: abort.signal, onEpochEnd: (e) => { if (e === 1) abort.abort(); } });
    expect(h.stopped).toBe('aborted');
    expect([started, stopped]).toEqual([5, 5]);
    // A loss that blows up: the error comes back and the workers stop.
    await expect(MODELS.dense().model.fit(X, y.map((v) => v * 1e200), { ...FIT, workers: 2, createWorker, learningRate: 1e3 })).rejects.toThrow(/the loss is/);
    expect([started, stopped]).toEqual([7, 7]);
    await expect(MODELS.dense().model.fit(X, y, { ...FIT, workers: 2, createWorker, setup: 'data:text/javascript,throw new Error("no")' })).rejects.toThrow(/setup module failed/);
    expect([started, stopped]).toEqual([9, 9]);
  });

  it('runs inside a fitMany worker exactly as here', async () => {
    const here = MODELS['gru, ragged sequences']();
    await here.model.fit(here.X, here.y, { ...FIT, ...here.options, workers: 2 });
    const there = MODELS['gru, ragged sequences']();
    const other = MODELS.dense();
    const hs = await nn.fitMany([{ ...there, options: { ...FIT, ...there.options, workers: 2 } }, { ...other, options: FIT }], { workers: 2 });
    expect(hs.workers).toBe(2);
    expect(hs[0].workers).toBe(2);
    expect(json(there.model)).toBe(json(here.model));
  });

  it('refuses fitSync, L-BFGS and a bad count', async () => {
    const { model } = MODELS.dense();
    expect(() => model.fitSync(X, y, { workers: 2 })).toThrow(/fitSync: workers need fit/);
    await expect(model.fit(X, y, { optimizer: 'lbfgs', workers: 2 })).rejects.toThrow(/L-BFGS does not take workers/);
    await expect(model.fit(X, y, { workers: 0 })).rejects.toThrow(/workers must be a positive integer or 'auto'/);
    expect(() => model.fitSync(X, y, { epochs: 1, workers: 1 })).not.toThrow();
  });
});
