/**
 * Dropout, concrete dropout, the Gaussian head, ensembles: what the model
 * says about what it does not know.
 */
import { describe, expect, it } from 'vitest';
import { createRng } from '@tangent.to/proba';
import nn from '../src/index.js';
import { linearData } from './_data.js';

const { X, y } = linearData(150, { noise: 0.05 });

describe('dropout', () => {
  it('is off at predict and on with samples', async () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.dropout(0.3)(nn.dense(8, { activation: 'relu' })(x))), { seed: 5 });
    await m.fit(X, y, { epochs: 20, learningRate: 0.02 });
    const a = m.predict(X.slice(0, 4)), b = m.predict(X.slice(0, 4));
    expect(a).toEqual(b);
    const p = m.predict(X.slice(0, 4), { samples: 30, seed: 1 });
    expect(p.mean).toHaveLength(4);
    expect(Math.max(...p.epistemic)).toBeGreaterThan(0);
    expect(p.aleatoric.every((v) => v === 0)).toBe(true);
    expect(m.predict(X.slice(0, 4), { samples: 30, seed: 1 }).mean).toEqual(p.mean);   // seeded
  });

  it.each([
    ['binaryCrossEntropy', (logit) => 1 / (1 + Math.exp(-logit))],
    ['poissonNLL', Math.exp],
  ])('decodes each %s draw before computing uncertainty', (loss, decode) => {
    const x = nn.input(1);
    const m = nn.model(x, nn.dense(1, { name: 'head' })(nn.dropout(0.5)(x)), { loss });
    m.setParams({ 'head/W': [0.5], 'head/b': [-2] });
    const rows = [[1], [2]];
    const samples = 12;
    const seed = 5;
    const rng = createRng(seed);
    const draws = Array.from({ length: samples }, () =>
      rows.map(([value]) => decode(rng.float() < 0.5 ? -2 : value - 2))
    );

    const result = m.predict(rows, { samples, seed });
    rows.forEach((_, i) => {
      const mean = draws.reduce((total, draw) => total + draw[i], 0) / samples;
      const variance = draws.reduce((total, draw) => total + (draw[i] - mean) ** 2, 0) / samples;
      expect(result.mean[i]).toBeCloseTo(mean, 12);
      expect(result.epistemic[i]).toBeCloseTo(Math.sqrt(variance), 12);
      expect(result.std[i]).toBeCloseTo(Math.sqrt(variance), 12);
      expect(result.aleatoric[i]).toBe(0);
    });
  });

  it('preserves the point rate and zero spread for a deterministic Poisson head', () => {
    const x = nn.input(1);
    const m = nn.model(x, nn.dense(1, { name: 'head' })(x), { loss: 'poissonNLL' });
    m.setParams({ 'head/W': [0], 'head/b': [500] });
    const rows = [[0]];
    expect(m.predict(rows, { samples: 3 })).toEqual({
      mean: m.predict(rows), std: [0], epistemic: [0], aleatoric: [0],
    });
  });
});

describe('the Gaussian head', () => {
  it('learns a noise level near the truth and returns it', async () => {
    const noisy = linearData(400, { noise: 0.3, seed: 9 });
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(2)(x), { loss: 'gaussianNLL', seed: 2 });
    await m.fit(noisy.X, noisy.y, { optimizer: 'lbfgs', epochs: 200 });
    const { mean, std } = m.predict(noisy.X.slice(0, 5), { returnStd: true });
    expect(mean).toHaveLength(5);
    // noise = 0.3 · (sum of three uniforms on [-0.5, 0.5]) has sd 0.3 · sqrt(3/12) ≈ 0.15
    std.forEach((s) => expect(s).toBeGreaterThan(0.1));
    std.forEach((s) => expect(s).toBeLessThan(0.25));
    const mc = m.predict(noisy.X.slice(0, 5), { samples: 5 });
    mc.aleatoric.forEach((a, i) => expect(a).toBeCloseTo(std[i], 6));   // no dropout: all aleatoric
  });
});

describe('concrete dropout', () => {
  it('its gradient in the rate matches finite differences', () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.concreteDropout(nn.dense(6, { activation: 'tanh' }), { perFeature: true })(x)), { seed: 3 });
    const r = nn.checkGradients(m, X.slice(0, 20), y.slice(0, 20));
    expect(r.maxRelativeError).toBeLessThan(1e-5);
  });

  it('the learned rate falls as N grows on the same process', async () => {
    const rateAfter = async (n) => {
      const d = linearData(n, { noise: 0.1, seed: 11 });
      const x = nn.input(3);
      const m = nn.model(x, nn.dense(1)(nn.concreteDropout(nn.dense(8, { activation: 'relu' }), { initRate: 0.3 })(x)), { seed: 3 });
      await m.fit(d.X, d.y, { epochs: 40, learningRate: 0.02, batchSize: 25 });
      const p = m.params['concreteDropout_1/logitP'].data[0];
      return 1 / (1 + Math.exp(-p));
    };
    const small = await rateAfter(50), large = await rateAfter(800);
    expect(large).toBeLessThan(small);
  }, 60000);

  it('gives a rate near one to a pure-noise column', async () => {
    const d = linearData(300, { seed: 12 });
    let s = 5;
    const Xn = d.X.map((r) => [...r, ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) - 0.5]);
    const x = nn.input(4);
    const m = nn.model(x, nn.dense(1)(nn.concreteDropout(nn.dense(1), { perFeature: true, initRate: 0.5 })(x)), { seed: 3 });
    await m.fit(Xn, d.y, { epochs: 150, learningRate: 0.03, batchSize: 50 });
    const rates = Array.from(m.params['concreteDropout_1/logitP'].data, (v) => 1 / (1 + Math.exp(-v)));
    expect(rates[3]).toBeGreaterThan(Math.max(rates[0], rates[1], rates[2]));
  }, 60000);
});

describe('ensemble', () => {
  it('members differ and their spread is the epistemic part', async () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.dense(4, { activation: 'tanh' })(x)), { seed: 1 });
    const e = await nn.ensemble(m, X, y, { members: 3, fit: { epochs: 10, learningRate: 0.05 } });
    expect(e.members).toHaveLength(3);
    const p = e.predict(X.slice(0, 3));
    expect(p.mean).toHaveLength(3);
    expect(Math.max(...p.epistemic)).toBeGreaterThan(0);
  });
});
