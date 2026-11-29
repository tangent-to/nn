/**
 * 1D convolution and pooling over sequences.
 *
 * References: tests/references/conv_reference.py runs every sequence ALONE
 * through PyTorch's conv1d, max_pool1d and avg_pool1d in float64 (outputs,
 * gradients of L = sum(weight · output) for the input and the weights);
 * conv_reference.R writes the sums out as loops in base R. nn runs the
 * sequences as ONE batch, padded and masked where their lengths differ
 * ('same' padding).
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mul, sum, valueAndGrad } from '@tangent.to/grad';
import nn from '../src/index.js';
import { Conv1d, Pool1d } from '../src/layers/convolution.js';
import { sequenceTensor } from '../src/model.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { cases } = load('conv-cases.json');
const torch = load('conv-torch.json').results;
const R = load('conv-r.json').results;
const flat = (a) => [].concat(a).flatMap((v) => (Array.isArray(v) ? flat(v) : [v]));
const worst = (got, want) => {
  const a = flat(got);
  const b = flat(want);
  expect(a.length).toBe(b.length);
  return a.reduce((e, v, i) => Math.max(e, Math.abs(v - b[i]) / (1 + Math.abs(b[i]))), 0);
};
const TOL = 1e-12;
const tensor = (t) => ({ data: Float64Array.from(t.data), shape: t.shape.slice() });

const layerOf = (c) => (c.kind === 'conv1d'
  ? new Conv1d(c.args.filters, c.args.kernelSize, c.args)
  : new Pool1d(c.kind === 'maxPool1d' ? 'max' : 'avg', c.args.size, c.args));

/** Rows `i`, steps `0 … L_i − 1` of a `[n, T, d]` buffer. */
const rows = (data, T, d, lengths) => lengths.map((L, i) => Array.from({ length: L }, (_, t) => Array.from(data.subarray((i * T + t) * d, (i * T + t + 1) * d))));

/** The case's sequences as one batch: objective, gradients, and each sequence's real output steps. */
function batch(c, seqs, weights) {
  const layer = layerOf(c);
  const inputs = sequenceTensor(seqs, [null, c.features], 'test');
  const [n, T, F] = inputs.X.shape;
  const outLengths = weights.map((w) => w.length);
  const Tout = Math.max(...outLengths);
  const width = weights[0][0].length;
  const wdata = new Float64Array(n * Tout * width);
  weights.forEach((w, i) => w.forEach((row, t) => wdata.set(row, (i * Tout + t) * width)));
  const feed = { weight: { data: wdata, shape: [n, Tout, width] }, ...(inputs.mask ? { mask: inputs.mask } : {}) };
  const params = { X: inputs.X, ...Object.fromEntries(Object.entries(c.params).map(([k, t]) => [k, tensor(t)])) };
  let out;
  const f = (p, i) => {
    const { X, ...own } = p;
    out = layer.compute(own, [X], { mask: i.mask ?? null, feed: i, training: false });
    return sum(mul(out, i.weight));
  };
  const { value, gradient } = valueAndGrad(f)(params, feed);
  expect(out.shape).toEqual([n, Tout, width]);
  return {
    value, gradient,
    output: rows(out.data, Tout, width, outLengths),
    gradX: rows(gradient.X.data, T, F, seqs.map((q) => q.length)),
  };
}

describe('conv1d and pooling against PyTorch and R (float64)', () => {
  it('has the same cases in all three fixtures', () => {
    expect(torch.map((r) => r.name)).toEqual(cases.map((c) => c.name));
    expect(R.map((r) => r.name)).toEqual(cases.map((c) => c.name));
  });

  cases.forEach((c, k) => {
    it(`${c.name}: outputs, objective and gradients (input and weights)`, () => {
      const got = batch(c, c.x, c.weight);
      expect(worst(got.output, torch[k].output)).toBeLessThan(TOL);
      expect(worst(got.output, R[k].output)).toBeLessThan(TOL);
      for (const ref of [torch[k].objective, R[k].objective]) expect(Math.abs(got.value - ref) / (1 + Math.abs(ref))).toBeLessThan(TOL);
      expect(worst(got.gradX, torch[k].gradX)).toBeLessThan(TOL);
      for (const [name, ref] of Object.entries(torch[k].grads)) {
        expect(got.gradient[name].shape).toEqual(ref.shape);
        expect(worst(Array.from(got.gradient[name].data), ref.data)).toBeLessThan(TOL);
      }
    });
  });

  cases.filter((c) => c.args.padding === 'same').forEach((c) => {
    it(`${c.name}: each sequence bit for bit the same alone as in the padded batch`, () => {
      const all = batch(c, c.x, c.weight);
      expect(new Set(c.x.map((q) => q.length)).size).toBeGreaterThan(1);
      c.x.forEach((q, i) => {
        const alone = batch(c, [q], [c.weight[i]]);
        expect(alone.output[0]).toEqual(all.output[i]);
        expect(alone.gradX[0]).toEqual(all.gradX[i]);
      });
    });
  });
});

let s = 23;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;

describe('convolutional models', () => {
  // Spectra: 40 values per row, a peak whose position sets the target.
  const spectra = Array.from({ length: 60 }, () => {
    const at = 8 + 24 * (u() + 1) / 2;
    return { row: Array.from({ length: 40 }, (_, t) => Math.exp(-((t - at) ** 2) / 8) + 0.05 * u()), at };
  });
  const X = spectra.map((r) => r.row);
  const y = spectra.map((r) => r.at / 40);
  const spectrumModel = (seed) => nn.sequential([
    nn.input([40, 1]),
    nn.conv1d(4, 5, { activation: 'relu' }),
    nn.maxPool1d(2),
    nn.conv1d(3, 3, { dilation: 2, stride: 2, activation: 'tanh' }),
    nn.avgPool1d(2, { stride: 1 }),
    nn.flatten(),
    nn.dense(1),
  ], { seed });

  it('fits spectra given as rows of numbers, and reloads to the same predictions', async () => {
    const m = spectrumModel(3);
    expect(m.summary()).toMatch(/conv1d_1 +conv1d +\[36×4\] +24 params/);
    expect(m.summary()).toMatch(/maxPool1d_1 +maxPool1d +\[18×4\] +0 params/);
    expect(m.summary()).toMatch(/conv1d_2 +conv1d +\[7×3\]/);
    expect(m.summary()).toMatch(/avgPool1d_1 +avgPool1d +\[6×3\]/);
    expect(m.params['conv1d_1/W'].shape).toEqual([5, 1, 4]);
    const before = m.evaluate(X, y);
    await m.fit(X, y, { optimizer: 'adam', learningRate: 0.01, epochs: 40, batchSize: 16 });
    expect(m.evaluate(X, y)).toBeLessThan(0.3 * before);
    const json = JSON.parse(JSON.stringify(m));
    expect(json.format).toBe('nn/2');
    const back = nn.fromJSON(json);
    expect(back.predict(X.slice(0, 5))).toEqual(m.predict(X.slice(0, 5)));
    expect(back.summary()).toBe(m.summary());
  });

  it('a seed reproduces the weights; Glorot uniform on fans k·F and k·filters, He with relu', () => {
    expect(spectrumModel(4).getParams()).toEqual(spectrumModel(4).getParams());
    const m = nn.sequential([nn.input([30, 6]), nn.conv1d(10, 4), nn.conv1d(8, 3, { activation: 'relu' }), nn.globalPool()], { seed: 2 });
    const limit = (W) => Math.max(...W.data.map(Math.abs));
    expect(limit(m.params['conv1d_1/W'])).toBeLessThan(Math.sqrt(6 / (4 * (6 + 10))));
    expect(limit(m.params['conv1d_1/W'])).toBeGreaterThan(0.95 * Math.sqrt(6 / (4 * (6 + 10))));
    expect(limit(m.params['conv1d_2/W'])).toBeLessThan(Math.sqrt(6 / (3 * 10)));
    expect(limit(m.params['conv1d_2/W'])).toBeGreaterThan(0.95 * Math.sqrt(6 / (3 * 10)));
    expect(Array.from(m.params['conv1d_1/b'].data)).toEqual(new Array(10).fill(0));
  });

  it('checkGradients: strided, dilated and pooled', () => {
    const m = spectrumModel(5);
    expect(nn.checkGradients(m, X.slice(0, 6), y.slice(0, 6), { perTensor: 5 }).maxRelativeError).toBeLessThan(1e-6);
  });

  it('padding "same" on sequences of any length: one per step, the same alone as in a batch', () => {
    const seqs = Array.from({ length: 7 }, (_, i) => Array.from({ length: 2 + i }, () => [u(), u()]));
    const yStep = seqs.map((q) => q.map(([a, b]) => a - b));
    const m = nn.sequential([nn.input([null, 2]), nn.dense(3, { activation: 'tanh' }), nn.conv1d(4, 3, { padding: 'same', dilation: 2 }), nn.conv1d(1, 4, { padding: 'same' })], { seed: 6 });
    const all = m.predict(seqs);
    seqs.forEach((q, i) => expect(m.predict([q])[0]).toEqual(all[i]));
    expect(nn.checkGradients(m, seqs, yStep, { perTensor: 4 }).maxRelativeError).toBeLessThan(1e-6);
    const pooled = nn.sequential([nn.input([null, 2]), nn.conv1d(4, 3, { padding: 'same' }), nn.globalPool({ mode: 'max' }), nn.dense(1)], { seed: 7 });
    const p = pooled.predict(seqs);
    seqs.forEach((q, i) => expect(pooled.predict([q])[0]).toEqual(p[i]));
  });

  it('refuses what it cannot do exactly, naming the way out', () => {
    const open = nn.input([null, 2]);
    expect(() => nn.conv1d(3, 3)(open)).toThrow(/conv1d: padding "valid" changes the number of steps.*padding "same"/);
    expect(() => nn.maxPool1d(2)(open)).toThrow(/maxPool1d: pooling changes the number of steps/);
    expect(() => nn.avgPool1d(2)(open)).toThrow(/avgPool1d: pooling changes the number of steps/);
    expect(() => nn.conv1d(3, 3, { padding: 'same', stride: 2 })).toThrow(/needs stride 1/);
    expect(() => nn.conv1d(3, 3)(nn.input(50))).toThrow(/nn\.input\(\[50, 1\]\)/);
    expect(() => nn.conv1d(3, 6, { dilation: 2 })(nn.input([10, 1]))).toThrow(/a kernel spanning 11 steps does not fit in 10/);
    expect(() => nn.maxPool1d(4)(nn.input([3, 1]))).toThrow(/a window of 4 steps does not fit in 3/);
    expect(() => nn.conv1d(3, 2, { padding: 'causal' })).toThrow(/padding is "valid" or "same"/);
    // A fixed length with shorter sequences: padded, which a 'valid' convolution would read.
    const m = nn.sequential([nn.input([6, 1]), nn.conv1d(2, 3), nn.flatten(), nn.dense(1)], { seed: 1 });
    expect(() => m.predict([[1, 2, 3, 4]])).toThrow(/conv1d_1.*padded.*Give every sequence 6 steps/);
    expect(m.predict([[1, 2, 3, 4, 5, 6]])).toHaveLength(1);
  });

  it('fitMany rebuilds them in workers: the same model as fitting here', async () => {
    const jobs = () => [{ model: spectrumModel(8), X, y, options: { epochs: 3, batchSize: 16 } },
      { model: spectrumModel(9), X: X.slice(0, 30), y: y.slice(0, 30), options: { optimizer: 'lbfgs', epochs: 5 } }];
    const here = jobs();
    await nn.fitMany(here);
    const there = jobs();
    const h = await nn.fitMany(there, { workers: 2 });
    expect(h.workers).toBe(2);
    there.forEach((j, i) => expect(JSON.stringify(j.model)).toBe(JSON.stringify(here[i].model)));
  });
});
