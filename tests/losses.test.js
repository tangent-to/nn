/**
 * Every loss differentiates correctly and reads its head; weights exclude rows.
 */
import { describe, expect, it } from 'vitest';
import nn from '../src/index.js';
import { linearData } from './_data.js';

const { X, y } = linearData(30, { noise: 0.1 });

describe('losses', () => {
  const heads = [
    ['mse', 1, y], ['mae', 1, y], [nn.losses.huber(0.5), 1, y],
    ['gaussianNLL', 2, y], [nn.losses.studentTNLL({ nu: 3 }), 2, y],
    ['poissonNLL', 1, y.map((v) => Math.round(Math.abs(v) * 3))],
    ['binaryCrossEntropy', 1, y.map((v) => (v > 0 ? 1 : 0))],
  ];
  for (const [loss, k, target] of heads) {
    const name = typeof loss === 'string' ? loss : loss.lossName;
    it(`${name}: gradient against finite differences`, () => {
      const x = nn.input(3);
      const m = nn.model(x, nn.dense(k)(nn.dense(5, { activation: 'tanh' })(x)), { loss, seed: 2 });
      expect(nn.checkGradients(m, X, target).maxRelativeError).toBeLessThan(1e-5);
    });
  }

  it('the Poisson and logit heads predict on the rate and probability scales', async () => {
    const counts = y.map((v) => Math.round(Math.abs(v) * 3));
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(x), { loss: 'poissonNLL', seed: 1 });
    await m.fit(X, counts, { optimizer: 'lbfgs', epochs: 50 });
    m.predict(X.slice(0, 5)).forEach((r) => expect(r).toBeGreaterThan(0));
    const g = m.predictGradient(X[0]);
    expect(g).toHaveLength(3);
    const b = nn.model(x, nn.dense(1)(x), { loss: 'binaryCrossEntropy', seed: 1 });
    await b.fit(X, y.map((v) => (v > 0 ? 1 : 0)), { optimizer: 'lbfgs', epochs: 50 });
    // Separable labels drive the logit off to infinity; the probability stays a probability.
    b.predict(X.slice(0, 5)).forEach((p) => { expect(p).toBeGreaterThanOrEqual(0); expect(p).toBeLessThanOrEqual(1); });
  });

  it('a zero weight removes a row from the mean', () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(x), { seed: 1 });
    const full = m.evaluate(X.slice(0, 10), y.slice(0, 10));
    const yBad = y.slice(0, 10).map((v, i) => (i === 0 ? 1e6 : v));
    const w = yBad.map((_, i) => (i === 0 ? 0 : 1));
    const weighted = m.evaluate(X.slice(0, 10), yBad, { sampleWeight: w });
    const without = m.evaluate(X.slice(1, 10), y.slice(1, 10));
    expect(weighted).toBeCloseTo(without, 10);
    expect(weighted).not.toBeCloseTo(full, 3);

    const yMissing = y.slice(0, 10).map((v, i) => (i === 0 ? NaN : v));
    expect(m.evaluate(X.slice(0, 10), yMissing, { sampleWeight: w })).toBeCloseTo(without, 10);
    expect(() => m.evaluate(X.slice(0, 10), yMissing)).toThrow(/non-finite target/);
    expect(() => m.evaluate(X.slice(0, 10), yMissing, { sampleWeight: yMissing.map(() => 1) })).toThrow(/non-finite target/);
  });

  it('refuses an output width that does not fit the head', () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(x), { loss: 'gaussianNLL' });
    expect(() => m.evaluate(X, y)).toThrow(/needs 2 output columns/);
  });
});
