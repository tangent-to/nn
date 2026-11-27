/**
 * The graph, the model and the loop, on problems with known answers.
 */
import { describe, expect, it } from 'vitest';
import nn from '../src/index.js';
import { linearData } from './_data.js';

const linear = (seed = 1) => {
  const x = nn.input(3);
  return nn.model(x, nn.dense(1)(x), { seed });
};

describe('graph', () => {
  it('names layers in creation order and reports shapes', () => {
    const x = nn.input(5);
    const a = nn.dense(4, { activation: 'relu' })(nn.slice(x, 0, 3));
    const b = nn.dense(2)(nn.slice(x, 3, 2));
    const m = nn.model(x, nn.dense(1)(nn.concat([a, b])));
    expect(m.layers.map((l) => l.name)).toEqual(['slice_1', 'dense_1', 'slice_2', 'dense_2', 'concat_1', 'dense_3']);
    expect(m.outputShape).toEqual([1]);
    expect(m.nParams).toBe(3 * 4 + 4 + 2 * 2 + 2 + 6 + 1);
    expect(m.summary()).toContain('dense_3');
  });

  it('a layer applied twice shares its weights', () => {
    const x = nn.input(2);
    const shared = nn.dense(3);
    const m = nn.model(x, nn.add([shared(x), shared(x)]));
    expect(Object.keys(m.params).sort()).toEqual(['dense_1/W', 'dense_1/b']);
    expect(m.predict([[1, 2]])[0]).toHaveLength(3);
  });

  it('refuses what it cannot trace', () => {
    const x = nn.input(2);
    const other = nn.input(2);
    expect(() => nn.model(x, nn.dense(1)(other))).toThrow(/does not depend on the input|not the model's input/);
    expect(() => nn.dense(0)).toThrow(/positive unit count/);
    expect(() => nn.dense(2, { activation: 'nope' })).toThrow(/unknown activation/);
    expect(() => nn.slice(x, 1, 5)).toThrow(/exceeds/);
    expect(() => nn.model(x, nn.dense(1)(x), { loss: 'poissonNLL', normalizeY: true })).toThrow(/normalizeY/);
  });
});

describe('fit recovers a linear map', () => {
  const { X, y } = linearData();

  it('exactly, with L-BFGS', async () => {
    const m = linear();
    const h = await m.fit(X, y, { optimizer: 'lbfgs', epochs: 100, tol: 1e-10 });
    expect(h.loss.at(-1)).toBeLessThan(1e-10);
    expect(Array.from(m.params['dense_1/W'].data).map((v) => +v.toFixed(6))).toEqual([1, -2, 0.5]);
    expect(m.params['dense_1/b'].data[0]).toBeCloseTo(0.3, 6);
    expect(m.predict([[1, 1, 1]])[0]).toBeCloseTo(-0.2, 5);
  });

  it('closely, with Adam, and the history has one entry per epoch', async () => {
    const m = linear();
    const h = await m.fit(X, y, { optimizer: 'adam', learningRate: 0.05, epochs: 150, batchSize: 50 });
    expect(h.loss).toHaveLength(150);
    expect(h.loss.at(-1)).toBeLessThan(1e-3);
    expect(h.loss.at(-1)).toBeLessThan(h.loss[0]);
  });

  it('with sgd, momentum and rmsprop too', async () => {
    for (const optimizer of ['sgd', 'momentum', 'rmsprop']) {
      const m = linear();
      const h = await m.fit(X, y, { optimizer, learningRate: optimizer === 'rmsprop' ? 0.01 : 0.1, epochs: 100, batchSize: 50 });
      expect(h.loss.at(-1)).toBeLessThan(0.02);
    }
  });
});

describe('predictGradient', () => {
  it('matches finite differences through a nonlinear network, on the target scale', async () => {
    const { X, y } = linearData(100);
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.dense(6, { activation: 'tanh' })(x)), { seed: 4, normalizeY: true });
    await m.fit(X, y.map((v) => 10 * v), { optimizer: 'lbfgs', epochs: 30 });
    const p = [0.1, -0.2, 0.3];
    const g = m.predictGradient(p);
    for (let j = 0; j < 3; j++) {
      const up = p.slice(), dn = p.slice();
      up[j] += 1e-5; dn[j] -= 1e-5;
      const fd = (m.predict([up])[0] - m.predict([dn])[0]) / 2e-5;
      expect(g[j]).toBeCloseTo(fd, 4);
    }
  });
});

describe('the loop', () => {
  const { X, y } = linearData(120, { noise: 0.1 });

  it('holds out a validation split and logs its loss', async () => {
    const m = linear();
    const h = await m.fit(X, y, { epochs: 5, validationSplit: 0.25, learningRate: 0.05 });
    expect(h.valLoss).toHaveLength(5);
  });

  it('early stopping restores the best weights', async () => {
    const m = linear(2);
    const es = nn.callbacks.earlyStopping({ patience: 3, restoreBest: true });
    let bestLogged = Infinity;
    const h = await m.fit(X, y, {
      epochs: 200, validationSplit: 0.25, learningRate: 0.3, batchSize: 16,   // deliberately noisy
      callbacks: [es], onEpochEnd: (_e, logs) => { bestLogged = Math.min(bestLogged, logs.valLoss); },
    });
    expect(h.stopped).toMatch(/early stopping/);
    expect(h.epochs).toBeLessThan(200);
    expect(es.best()).toBeCloseTo(bestLogged, 10);
  });

  it('stops on an AbortSignal between epochs', async () => {
    const m = linear();
    const c = new AbortController();
    const h = await m.fit(X, y, { epochs: 50, signal: c.signal, onEpochEnd: (e) => { if (e === 2) c.abort(); } });
    expect(h.epochs).toBe(3);
    expect(h.stopped).toBe('aborted');
  });

  it('names the likely causes of a non-finite loss', async () => {
    const m = linear();
    await expect(m.fit(X, y.map((v) => v * 1e6), { optimizer: 'sgd', learningRate: 1e5, epochs: 20 })).rejects.toThrow(/normalizeY|learning rate/);
  });

  it('ignores rows whose target is missing, given a zero weight', async () => {
    const yGap = y.map((v, i) => (i % 5 === 0 ? NaN : v));
    const w = y.map((_, i) => (i % 5 === 0 ? 0 : 1));
    const m = linear();
    const h = await m.fit(X, yGap, { optimizer: 'lbfgs', epochs: 50, sampleWeight: w });
    expect(Number.isFinite(h.loss.at(-1))).toBe(true);
    expect(m.params['dense_1/W'].data[1]).toBeCloseTo(-2, 1);
  });

  it('rejects non-finite targets with positive weights in fit and skips zero-weight minibatches', async () => {
    const m = linear();
    const yBad = y.map((v, i) => (i === 3 ? NaN : v));
    await expect(m.fit(X, yBad, { epochs: 5 })).rejects.toThrow(/non-finite target/);
    const wPos = y.map((_, i) => (i === 3 ? 0.5 : 1));
    await expect(m.fit(X, yBad, { epochs: 5, sampleWeight: wPos })).rejects.toThrow(/non-finite target/);
    const yInf = y.map((v, i) => (i === 4 ? Infinity : v));
    await expect(m.fit(X, yInf, { epochs: 5 })).rejects.toThrow(/non-finite target/);

    // Zero-total-weight minibatches (here unshuffled, batchSize=4, first 8 rows weight 0) must be skipped cleanly.
    const ySparse = y.map((v, i) => (i < 8 ? NaN : v));
    const wSparse = y.map((_, i) => (i < 8 ? 0 : 1));
    const mSparse = linear();
    const h = await mSparse.fit(X, ySparse, {
      epochs: 20, batchSize: 4, shuffle: false, sampleWeight: wSparse, learningRate: 0.05,
    });
    expect(Number.isFinite(h.loss.at(-1))).toBe(true);
    expect(mSparse.evaluate(X, ySparse, { sampleWeight: wSparse })).toBeCloseTo(
      mSparse.evaluate(X.slice(8), y.slice(8)),
      10,
    );
  });

  it('a learning-rate schedule is read by the next step', async () => {
    const m = linear();
    const seen = [];
    await m.fit(X, y, {
      epochs: 3, learningRate: 0.1,
      callbacks: [nn.callbacks.learningRateScheduler((e, lr) => lr / 2), { onEpochEnd: (_e, _l, ctx) => seen.push(ctx.optimizerOptions.learningRate) }],
    });
    expect(seen).toEqual([0.05, 0.025, 0.0125]);
  });

  it('clips the gradient norm', async () => {
    const m = linear();
    const h = await m.fit(X, y.map((v) => v * 1e3), { optimizer: 'sgd', learningRate: 0.1, epochs: 3, clipNorm: 1 });
    expect(Number.isFinite(h.loss.at(-1))).toBe(true);
  });

  it('refuses L-BFGS on a stochastic model', async () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.dropout(0.5)(x)));
    await expect(m.fit(X, y, { optimizer: 'lbfgs' })).rejects.toThrow(/L-BFGS needs a deterministic objective/);
  });

  it('normalizeY: the loss trains on standardized targets, predict answers on the raw scale', async () => {
    const exact = linearData(120);                     // no noise: the map is recoverable
    const x = nn.input(3);
    const mm = nn.model(x, nn.dense(1)(x), { normalizeY: true, seed: 1 });
    const big = exact.y.map((v) => 1000 * v + 5000);
    const h = await mm.fit(exact.X, big, { optimizer: 'lbfgs', epochs: 100 });
    expect(h.loss.at(-1)).toBeLessThan(1e-8);          // standardized units
    expect(mm.predict([exact.X[0]])[0]).toBeCloseTo(big[0], 2);
    expect(mm.evaluate(exact.X, big)).toBeLessThan(1e-8);
  });
});

describe('fitSync', () => {
  it('is the same loop, blocking, with the same result for the same seed', async () => {
    const { X, y } = linearData(80);
    const a = linear(3), b = linear(3);
    const ha = await a.fit(X, y, { epochs: 20, learningRate: 0.05, batchSize: 20 });
    const hb = b.fitSync(X, y, { epochs: 20, learningRate: 0.05, batchSize: 20 });
    expect(hb.loss).toEqual(ha.loss);
    expect(Array.from(b.params['dense_1/W'].data)).toEqual(Array.from(a.params['dense_1/W'].data));
    expect(b.fitSync(X, y, { optimizer: 'lbfgs', epochs: 50 }).stopped).toBe('converged');
  });
});

describe('clone and parameters', () => {
  it('clone has the same architecture and different weights; setParams copies', () => {
    const m = linear(1);
    const c = m.clone();
    expect(Object.keys(c.params)).toEqual(Object.keys(m.params));
    expect(Array.from(c.params['dense_1/W'].data)).not.toEqual(Array.from(m.params['dense_1/W'].data));
    c.setParams(m.getParams());
    expect(Array.from(c.params['dense_1/W'].data)).toEqual(Array.from(m.params['dense_1/W'].data));
    expect(() => c.setParams({})).toThrow(/missing/);
  });
});
