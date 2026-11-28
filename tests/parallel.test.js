/**
 * fitMany and ensemble in workers: every model must come back bit for bit
 * the model a fit in this thread makes (parameters, target scaling, the
 * generator's position, the history), whatever the number of workers.
 * Run here in Node (worker_threads); tests/runtimes/ runs the same check in
 * Deno and in browsers, from a page and from inside a worker.
 */
import { describe, expect, it } from 'vitest';
import * as grad from '@tangent.to/grad';
import nn from '../src/index.js';
import { check } from './runtimes/check.mjs';
import { register } from './runtimes/custom.mjs';

const setup = new URL('./runtimes/setup-node.mjs', import.meta.url).href;

let s = 17;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const X = Array.from({ length: 120 }, () => [u(), u(), u()]);
const y = X.map(([a, b, c]) => Math.sin(2 * a) + b * c);
const seqs = Array.from({ length: 24 }, (_, i) => Array.from({ length: 3 + (i % 5) }, () => [u(), u()]));
const ySeq = seqs.map((q) => q.reduce((a, r) => a + r[0] * r[1], 0));

const tabular = (seed) => nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.1), nn.dense(1)], { seed, normalizeY: true });
const plain = (seed) => nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dense(1)], { seed, normalizeY: true });
const recurrent = (seed) => nn.sequential([nn.input([null, 2]), nn.gru(6), nn.dense(1)], { seed });
const FIT = { optimizer: 'adam', learningRate: 0.01, epochs: 4, batchSize: 16, validationSplit: 0.2 };

/** Everything a fit leaves on a model. */
const state = (m) => ({ json: JSON.stringify(m.toJSON()), rng: m.rng.getState() });

function jobs() {
  return [
    { model: tabular(1), X, y, options: FIT },
    { model: recurrent(2), X: seqs, y: ySeq, options: { ...FIT, validationSplit: 0 } },
    { model: tabular(3), X: X.slice(0, 60), y: y.slice(0, 60), options: { ...FIT, epochs: 6 } },
    { model: plain(4), X, y, options: { optimizer: 'lbfgs', epochs: 20 } },
    { model: recurrent(5), X: seqs.slice(5), y: ySeq.slice(5), options: { ...FIT, validationSplit: 0, batchSize: 8 } },
  ];
}

describe('fitMany', () => {
  it('fits in workers exactly as in this thread, with 2 and 3 workers', async () => {
    const here = jobs();
    const histHere = await nn.fitMany(here);
    for (const workers of [2, 3]) {
      const there = jobs();
      const histThere = await nn.fitMany(there, { workers });
      expect(histThere.workers).toBe(workers);
      there.forEach((j, i) => expect(state(j.model)).toEqual(state(here[i].model)));
      expect([...histThere]).toEqual([...histHere]);
    }
  });

  it('starts from where the model\'s generator is, not where building it left it', async () => {
    const a = tabular(9);
    const b = tabular(9);
    for (const m of [a, b]) m.predict(X.slice(0, 3), { samples: 4 }); // draws from the generator
    await nn.fitMany([{ model: a, X, y, options: FIT }]);
    await nn.fitMany([{ model: b, X, y, options: FIT }, { model: tabular(10), X, y, options: FIT }], { workers: 2 });
    expect(state(b)).toEqual(state(a));
  });

  it('an ensemble in workers has the same members as one fitted here', async () => {
    const here = await nn.ensemble(tabular(21), X, y, { members: 3, fit: FIT });
    const there = await nn.ensemble(tabular(21), X, y, { members: 3, fit: FIT, workers: 3 });
    there.members.forEach((m, i) => expect(state(m)).toEqual(state(here.members[i])));
    expect(there.predict(X.slice(0, 5))).toEqual(here.predict(X.slice(0, 5)));
  });

  it('relays callbacks, metrics, checkpoints and an abort, and fits custom code registered by a setup module', async () => {
    const r = await check(nn, { grad, setup, register });
    expect(r.report).toMatch(/^identical/);
    expect(r.ok).toBe(true);
  });

  it('refuses what cannot cross when workers are asked for, and fits it here with auto', async () => {
    const { Scale } = register(nn, grad);
    const scaled = () => nn.sequential([nn.input(3), new Scale(), nn.dense(1)], { seed: 1 });
    const fnLoss = () => nn.sequential([nn.input(3), nn.dense(1)], { seed: 1, loss: (p, t, w) => nn.losses.weightedMean(grad.square(grad.sub(p, t)), w) });
    await expect(nn.fitMany([{ model: scaled(), X, y }, { model: tabular(2), X, y }], { workers: 2 }))
      .rejects.toThrow(/job 0 cannot run in a worker: the model has a custom layer \("scale"\): register it in a setup module/);
    await expect(nn.fitMany([{ model: fnLoss(), X, y }, { model: tabular(2), X, y }], { workers: 2, setup }))
      .rejects.toThrow(/custom loss that is not registered by name/);
    await expect(nn.fitMany([{ model: tabular(1), X, y, options: { optimizerOptions: { f: () => 1 } } }, { model: tabular(2), X, y }], { workers: 2 }))
      .rejects.toThrow(/a value a worker cannot receive \(options\.optimizerOptions\.f\)/);
    // auto: the custom layer's job runs here, the other in a worker, both as they would alone.
    const mixed = [{ model: scaled(), X, y, options: FIT }, { model: tabular(2), X, y, options: FIT }];
    const h = await nn.fitMany(mixed, { workers: 'auto' });
    expect(h.workers).toBe(1);
    const alone = [scaled(), tabular(2)];
    for (const m of alone) await m.fit(X, y, FIT);
    mixed.forEach((j, i) => expect(state(j.model)).toEqual(state(alone[i])));
  });

  it('a failing callback of the calling thread fails fitMany with its own error', async () => {
    const boom = { onEpochEnd: () => { throw new Error('boom at the end of an epoch'); } };
    await expect(nn.fitMany([{ model: tabular(1), X, y, options: { ...FIT, callbacks: [boom] } }, { model: tabular(2), X, y }], { workers: 2 }))
      .rejects.toThrow('boom at the end of an epoch');
  });

  it('inside one of its own workers, fits here instead of starting more', async () => {
    const flag = Symbol.for('@tangent.to/nn.fitWorker');
    globalThis[flag] = true;
    try {
      const h = await nn.fitMany([{ model: tabular(1), X, y, options: FIT }, { model: tabular(2), X, y, options: FIT }], { workers: 2 });
      expect(h.workers).toBe(0);
    } finally {
      delete globalThis[flag];
    }
  });

  it('reports a failure inside a worker, and checks its arguments', async () => {
    await expect(nn.fitMany([{ model: tabular(1), X, y: y.slice(1) }, { model: tabular(2), X, y }], { workers: 2 }))
      .rejects.toThrow(/job 0 failed in a worker:[\s\S]*120 rows of X but 119 of y/);
    await expect(nn.fitMany([{ model: tabular(1), X, y }], { workers: 0 })).rejects.toThrow(/positive integer or 'auto'/);
    await expect(nn.fitMany([{ X, y }])).rejects.toThrow(/job 0 needs a model/);
  });
});
