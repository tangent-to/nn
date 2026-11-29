/**
 * Random Fourier features.
 *
 * References: tests/references/fourier_reference.py computes
 * [cos(2π x B), sin(2π x B)] in PyTorch float64 (outputs, gradients of
 * L = sum(weight · output) for x and B), fourier_reference.R in base R, on
 * the same x and B; nn reduces the angle exactly and calls grad's cos (src/layers/fourier.js).
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mul, sum, valueAndGrad } from '@tangent.to/grad';
import { createRng } from '@tangent.to/proba';
import nn from '../src/index.js';
import { FourierFeatures } from '../src/layers/fourier.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { cases } = load('fourier-cases.json');
const torch = load('fourier-torch.json').results;
const R = load('fourier-r.json').results;
const worst = (a, b) => {
  expect(a.length).toBe(b.length);
  let e = 0;
  for (let i = 0; i < b.length; i++) e = Math.max(e, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i])));
  return e;
};
const TOL = 1e-12;
const tensor = (t) => ({ data: Float64Array.from(t.data), shape: t.shape.slice() });

describe('fourierFeatures against PyTorch and R (float64)', () => {
  it('has the same cases in all three fixtures', () => {
    expect(torch.map((r) => r.name)).toEqual(cases.map((c) => c.name));
    expect(R.map((r) => r.name)).toEqual(cases.map((c) => c.name));
  });

  cases.forEach((c, k) => {
    it(`${c.name}: outputs, objective and gradients (x and B)`, () => {
      const layer = new FourierFeatures(c.args.m);
      let out;
      const f = (p, i) => {
        out = layer.compute({ B: p.B }, [p.x]);
        return sum(mul(out, i.weight));
      };
      const { value, gradient } = valueAndGrad(f)({ x: tensor(c.inputs.x), B: tensor(c.inputs.B) }, { weight: tensor(c.inputs.weight) });
      expect(out.shape).toEqual(torch[k].output.shape);
      expect(worst(out.data, torch[k].output.data)).toBeLessThan(TOL);
      expect(worst(out.data, R[k].output)).toBeLessThan(TOL);
      for (const ref of [torch[k].value, R[k].value]) expect(Math.abs(value - ref) / (1 + Math.abs(ref))).toBeLessThan(TOL);
      for (const name of ['x', 'B']) expect(worst(gradient[name].data, torch[k].grads[name].data)).toBeLessThan(TOL);
    });
  });
});

let s = 41;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const X = Array.from({ length: 80 }, () => [u(), u()]);
const y = X.map(([a, b]) => Math.sin(6 * a) * Math.cos(4 * b));

describe('fourierFeatures in a model', () => {
  const model = (seed, config = {}) => nn.sequential([nn.input(2), nn.fourierFeatures(16, { scale: 2, ...config }), nn.dense(16, { activation: 'tanh' }), nn.dense(1)], { seed });

  it('draws B from N(0, scale²) with the model\'s generator, or with its own seed', () => {
    expect(model(1).getParams()).toEqual(model(1).getParams());
    expect(model(1).params['fourierFeatures_1/B'].data).not.toEqual(model(2).params['fourierFeatures_1/B'].data);
    const own = createRng(77);
    const expected = Float64Array.from({ length: 32 }, () => 2 * own.normal());
    expect(model(1, { seed: 77 }).params['fourierFeatures_1/B'].data).toEqual(expected);
    expect(model(2, { seed: 77 }).params['fourierFeatures_1/B'].data).toEqual(expected);
    expect(model(1, { seed: 77 }).params['fourierFeatures_1/B'].shape).toEqual([2, 16]);
    // The spread: 3200 draws at scale 5.
    const big = nn.sequential([nn.input(4), nn.fourierFeatures(800, { scale: 5 }), nn.dense(1)], { seed: 3 }).params['fourierFeatures_1/B'].data;
    const sd = Math.sqrt(big.reduce((a, v) => a + v * v, 0) / big.length);
    expect(Math.abs(sd - 5)).toBeLessThan(0.2);
  });

  it('keeps B fixed in training (adam, clipNorm, L-BFGS), saved and reloaded', async () => {
    for (const options of [{ optimizer: 'adam', learningRate: 0.01, epochs: 5, batchSize: 16, clipNorm: 0.5 }, { optimizer: 'lbfgs', epochs: 10 }]) {
      const m = model(4);
      const before = m.getParams();
      await m.fit(X, y, options);
      expect(m.params['fourierFeatures_1/B'].data).toEqual(before['fourierFeatures_1/B'].data);
      expect(m.params['dense_1/W'].data).not.toEqual(before['dense_1/W'].data);
      const back = nn.fromJSON(JSON.parse(JSON.stringify(m)));
      expect(back.predict(X.slice(0, 4))).toEqual(m.predict(X.slice(0, 4)));
      expect(back.params['fourierFeatures_1/B'].data).toEqual(before['fourierFeatures_1/B'].data);
      await back.fit(X, y, { epochs: 2 });
      expect(back.params['fourierFeatures_1/B'].data).toEqual(before['fourierFeatures_1/B'].data);
    }
    const m = model(4);
    expect(m.summary()).toMatch(/fourierFeatures_1 +fourierFeatures +\[32\] +32 params, fixed/);
    expect(m.summary()).toMatch(/577 parameters \(32 fixed\)/);
    expect(JSON.parse(JSON.stringify(m)).format).toBe('nn/2');
  });

  it('with B fixed, trains the rest as if the features were the inputs (clipNorm on the rest alone)', async () => {
    const m = model(10);
    const B = m.params['fourierFeatures_1/B'].data;
    const features = X.map((x) => {
      const z = Array.from({ length: 16 }, (_, j) => 2 * Math.PI * (x[0] * B[j] + x[1] * B[16 + j]));
      return [...z.map(Math.cos), ...z.map(Math.sin)];
    });
    const plain = nn.sequential([nn.input(32), nn.dense(16, { activation: 'tanh' }), nn.dense(1)], { seed: 10 });
    plain.setParams({ 'dense_1/W': m.params['dense_1/W'], 'dense_1/b': m.params['dense_1/b'], 'dense_2/W': m.params['dense_2/W'], 'dense_2/b': m.params['dense_2/b'] });
    const options = { optimizer: 'adam', learningRate: 0.02, epochs: 6, batchSize: 10, clipNorm: 0.1, shuffle: false };
    await m.fit(X, y, options);
    await plain.fit(features, y, options);
    for (const k of ['dense_1/W', 'dense_2/W']) {
      m.params[k].data.forEach((v, i) => expect(Math.abs(v - plain.params[k].data[i])).toBeLessThan(1e-10));
    }
  });

  it('learns B with learnable: true, and fits a function a plain network of its size misses', async () => {
    const m = model(5, { learnable: true });
    const B = m.getParams()['fourierFeatures_1/B'].data;
    await m.fit(X, y, { optimizer: 'lbfgs', epochs: 200 });
    expect(m.params['fourierFeatures_1/B'].data).not.toEqual(B);
    expect(m.summary()).not.toMatch(/fixed/);
    const plain = nn.sequential([nn.input(2), nn.dense(16, { activation: 'tanh' }), nn.dense(1)], { seed: 5 });
    await plain.fit(X, y, { optimizer: 'lbfgs', epochs: 200 });
    expect(m.evaluate(X, y)).toBeLessThan(0.2 * plain.evaluate(X, y));
  }, 60000); // trains a model: 1 s alone, longer on a loaded machine

  it('checkGradients, B fixed and learned, on rows and on a sequence', () => {
    for (const learnable of [false, true]) {
      expect(nn.checkGradients(model(6, { learnable, scale: 4 }), X.slice(0, 8), y.slice(0, 8), { perTensor: 6 }).maxRelativeError).toBeLessThan(1e-6);
    }
    const seqs = [[[0.1, 0.2], [0.3, -0.5]], [[0.7, -0.1]], [[0.2, 0.2], [-0.4, 0.9], [0.5, 0.1]]];
    const m = nn.sequential([nn.input([null, 2]), nn.fourierFeatures(5, { learnable: true }), nn.gru(4), nn.dense(1)], { seed: 7 });
    expect(nn.checkGradients(m, seqs, [0.5, -1, 0.2], { perTensor: 6 }).maxRelativeError).toBeLessThan(1e-6);
  });

  it('fitMany rebuilds it in workers: the same model as fitting here', async () => {
    const jobs = () => [{ model: model(8), X, y, options: { epochs: 3, batchSize: 16 } }, { model: model(9, { learnable: true }), X, y, options: { optimizer: 'lbfgs', epochs: 5 } }];
    const here = jobs();
    await nn.fitMany(here);
    const there = jobs();
    expect((await nn.fitMany(there, { workers: 2 })).workers).toBe(2);
    there.forEach((j, i) => expect(JSON.stringify(j.model)).toBe(JSON.stringify(here[i].model)));
  });

  it('checks its arguments', () => {
    expect(() => nn.fourierFeatures(0)).toThrow(/positive number of frequencies/);
    expect(() => nn.fourierFeatures(4, { scale: -1 })).toThrow(/scale must be a positive number/);
    expect(() => nn.fourierFeatures(4, { seed: 1.5 })).toThrow(/seed must be an integer/);
  });
});
