/**
 * Softmax, multiclass cross-entropy, layer normalization and embeddings.
 *
 * References: tests/references/layers_reference.py (PyTorch, values and
 * autograd gradients) and layers_reference.R (base R, values), in float64.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mul, sum, valueAndGrad, variable } from '@tangent.to/grad';
import nn from '../src/index.js';
import { crossEntropy } from '../src/losses.js';
import { Embedding, LayerNorm } from '../src/layers/normalization.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { cases } = load('layers-cases.json');
const torch = load('layers-torch.json').results;
const R = load('layers-r.json').results;
const tensor = (t) => ({ data: Float64Array.from([].concat(t.data)), shape: [].concat(t.shape) });
const worst = (got, want) => {
  const a = Array.from(got);
  const b = [].concat(want);
  expect(a.length).toBe(b.length);
  return a.reduce((e, v, i) => Math.max(e, Math.abs(v - b[i]) / (1 + Math.abs(b[i]))), 0);
};
// A mean of 1000 and a spread of 0.001: x − mean cancels six digits (a
// condition number near 1e6), and the gradient divides by the spread again.
// Any two correct implementations differ by about 1e6 · eps there; PyTorch
// and R agree to 2e-12 on the value alone.
const tolOf = (name) => (name === 'layer_norm_offset' ? 1e-8 : 1e-12);

/** Labels as one-hot rows, as the model's classFeed builds them. */
function oneHot(labels, K) {
  const data = new Float64Array(labels.length * K);
  labels.forEach((c, i) => { data[i * K + c] = 1; });
  return { data, shape: [labels.length, K] };
}

/** The case's objective as a function of its differentiated tensors. */
function objectiveOf(c) {
  const inp = Object.fromEntries(Object.entries(c.inputs).map(([k, v]) => [k, tensor(v)]));
  switch (c.kind) {
    case 'softmax':
      return { params: { z: inp.z }, f: (p) => sum(mul(nn.activations.softmax(p.z), inp.weight)), out: (p) => nn.activations.softmax(p.z) };
    case 'crossEntropy': {
      const K = inp.z.shape[1];
      const y = c.args.soft ? inp.y : oneHot(Array.from(inp.y.data), K);
      const w = { data: inp.w.data, shape: [inp.w.data.length, 1] };
      return { params: { z: inp.z }, f: (p) => crossEntropy(p.z, y, w) };
    }
    case 'layerNorm': {
      const layer = new LayerNorm({ epsilon: c.args.epsilon });
      const out = (p) => layer.compute({ gamma: p.gamma, beta: p.beta }, [p.x]);
      return { params: { x: inp.x, gamma: inp.gamma, beta: inp.beta }, f: (p) => sum(mul(out(p), inp.weight)), out };
    }
    case 'embedding': {
      const layer = new Embedding(inp.table.shape[0], inp.table.shape[1]);
      // The layer takes a last axis of one code.
      const index = { data: inp.index.data, shape: [...inp.index.shape, 1] };
      const out = (p) => layer.compute({ table: p.table }, [variable(index)]);
      return { params: { table: inp.table }, f: (p) => sum(mul(out(p), inp.weight)), out };
    }
    default:
      return null;
  }
}

describe('against PyTorch and R (float64)', () => {
  it('has the same cases in all three fixtures', () => {
    expect(torch.map((r) => r.name)).toEqual(cases.map((c) => c.name));
    expect(R.map((r) => r.name)).toEqual(cases.map((c) => c.name));
  });

  cases.filter((c) => c.kind !== 'crossEntropyDense').forEach((c) => {
    it(c.name, () => {
      const k = cases.indexOf(c);
      const { params, f, out } = objectiveOf(c);
      const { value, gradient } = valueAndGrad(f)(params);
      const tol = tolOf(c.name);
      for (const ref of [torch[k].value, R[k].value]) expect(Math.abs(value - ref) / (1 + Math.abs(ref))).toBeLessThan(tol);
      for (const [name, g] of Object.entries(torch[k].grads)) expect(worst(gradient[name].data, g.data)).toBeLessThan(tol);
      if (out) {
        const vars = Object.fromEntries(Object.entries(params).map(([n, v]) => [n, variable(v)]));
        const o = out(vars).data;
        expect(worst(o, torch[k].output.data)).toBeLessThan(tol);
        expect(worst(o, R[k].output)).toBeLessThan(tol);
      }
    });
  });

  it('ce_dense: a model with the crossEntropy loss, from class labels, through fit\'s own targets', () => {
    const k = cases.findIndex((c) => c.name === 'ce_dense');
    const { inputs } = cases[k];
    const rows = (t) => Array.from({ length: t.shape[0] }, (_, i) => t.data.slice(i * t.shape[1], (i + 1) * t.shape[1]));
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(4)(x), { loss: 'crossEntropy' });
    m.setParams({ 'dense_1/W': inputs.W, 'dense_1/b': inputs.b });
    const feed = m.targetFeed(m.inputFeed(rows(inputs.X), 'test'), inputs.y.data, inputs.w.data, 'test');
    const { value, gradient } = m.compiled('train')(m.params, feed);
    expect(Math.abs(value - torch[k].value)).toBeLessThan(1e-13);
    expect(Math.abs(value - R[k].value)).toBeLessThan(1e-13);
    expect(worst(gradient['dense_1/W'].data, torch[k].grads.W.data)).toBeLessThan(1e-12);
    expect(worst(gradient['dense_1/b'].data, torch[k].grads.b.data)).toBeLessThan(1e-12);
  });
});

/** Three Gaussian clusters in the plane, labels 0, 1, 2. */
function clusters(n, seed) {
  let s = seed;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const g = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
  const centres = [[-2, 0], [2, 0], [0, 2.5]];
  const X = [];
  const y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 3;
    X.push([centres[c][0] + 0.7 * g(), centres[c][1] + 0.7 * g()]);
    y.push(c);
  }
  return { X, y };
}
const argmax = (r) => r.indexOf(Math.max(...r));
const accuracy = (labels, probs) => labels.filter((c, i) => argmax(probs[i]) === c).length / labels.length;

describe('multiclass models', () => {
  it('learn three classes, predict probabilities, and reload as nn/2', () => {
    const { X, y } = clusters(150, 7);
    const m = nn.sequential([nn.input(2), nn.dense(8, { activation: 'tanh' }), nn.layerNorm(), nn.dense(3)], { loss: 'crossEntropy', seed: 3 });
    const h = m.fitSync(X, y, { optimizer: 'adam', learningRate: 0.05, epochs: 60, batchSize: 16, validationSplit: 0.2, metrics: { accuracy } });
    expect(h.accuracy.at(-1)).toBeGreaterThan(0.9);
    const p = m.predict(X);
    expect(accuracy(y, p)).toBeGreaterThan(0.9);
    p.forEach((r) => expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12));
    const json = JSON.parse(JSON.stringify(m));
    expect(json.format).toBe('nn/2');
    expect(nn.fromJSON(json).predict(X)).toEqual(p);
    expect(m.evaluate(X, y, { metrics: { accuracy } }).accuracy).toBe(accuracy(y, p));
  });

  it('take probability rows as targets, and weights, with a missing label left out', () => {
    const { X, y } = clusters(30, 11);
    const soft = y.map((c) => [0, 1, 2].map((k) => (k === c ? 0.8 : 0.1)));
    const m = nn.sequential([nn.input(2), nn.dense(3)], { loss: 'crossEntropy', seed: 1 });
    expect(Number.isFinite(m.evaluate(X, soft))).toBe(true);
    const labels = y.slice();
    labels[4] = NaN;
    const w = y.map((_, i) => (i === 4 ? 0 : 1));
    const dropped = m.evaluate(X.filter((_, i) => i !== 4), y.filter((_, i) => i !== 4));
    expect(m.evaluate(X, labels, { sampleWeight: w })).toBeCloseTo(dropped, 14);
  });

  it('give Monte Carlo class probabilities with dropout, and gradients of the probabilities', () => {
    const { X, y } = clusters(60, 5);
    const m = nn.sequential([nn.input(2), nn.dense(6, { activation: 'tanh' }), nn.dropout(0.2), nn.dense(3)], { loss: 'crossEntropy', seed: 2 });
    m.fitSync(X, y, { epochs: 5, batchSize: 10 });
    const mc = m.predict(X.slice(0, 4), { samples: 5, seed: 1 });
    expect(mc.mean).toHaveLength(4);
    expect(mc.mean[0]).toHaveLength(3);
    mc.mean.forEach((r) => expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12));
    const x0 = [0.3, -0.4];
    const J = m.predictGradient(x0);
    const h = 1e-6;
    for (let c = 0; c < 2; c++) {
      const up = x0.slice(); up[c] += h;
      const dn = x0.slice(); dn[c] -= h;
      const [pu] = m.predict([up]);
      const [pd] = m.predict([dn]);
      for (let k = 0; k < 3; k++) expect(J[k][c]).toBeCloseTo((pu[k] - pd[k]) / (2 * h), 7);
    }
  });

  it('say what is wrong', () => {
    const x = nn.input(2);
    expect(() => nn.model(x, nn.dense(3, { activation: 'softmax' })(x), { loss: 'crossEntropy' })).toThrow(/takes logits; leave the softmax activation off the last layer/);
    expect(() => nn.model(x, nn.dense(1)(x), { loss: 'crossEntropy' })).toThrow(/one output column per class, at least 2/);
    expect(() => nn.model(x, nn.dense(3)(x), { loss: 'crossEntropy', normalizeY: true })).toThrow(/normalizeY applies to a mean or a Gaussian head, not to softmax/);
    const m = nn.model(x, nn.dense(3)(x), { loss: 'crossEntropy' });
    expect(() => m.evaluate([[1, 2]], [3])).toThrow(/row 0 is 3; expected a class label 0 to 2, or 3 probabilities/);
    expect(() => m.evaluate([[1, 2]], [1.5])).toThrow(/row 0 is 1.5/);
    expect(() => m.evaluate([[1, 2]], [[0.5, 0.5]])).toThrow(/row 0 has 2 probabilities, the model has 3 classes/);
  });
});

describe('embeddings', () => {
  it('learn an effect per category of a column, beside the numeric columns', () => {
    let s = 3;
    const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    const effect = [2, -1, 0.5, -2.5];
    const X = Array.from({ length: 200 }, () => [Math.floor(u() * 4), u() * 2 - 1]);
    const y = X.map(([site, v]) => effect[site] + 1.5 * v);
    const x = nn.input(2);
    const site = nn.flatten()(nn.embedding(4, 2)(nn.slice(x, 0, 1)));
    const out = nn.dense(1)(nn.concat([site, nn.slice(x, 1, 1)]));
    const m = nn.model(x, out, { seed: 4 });
    expect(site.shape).toEqual([2]);
    m.fitSync(X, y, { optimizer: 'lbfgs', epochs: 200 });
    expect(m.evaluate(X, y)).toBeLessThan(1e-6);
    expect(nn.fromJSON(JSON.parse(JSON.stringify(m))).predict(X)).toEqual(m.predict(X));
    expect(() => m.predict([[4, 0]])).toThrow(/gather: index 4 at position 0 is not a row of a table with 4 rows/);
  });

  it('feed a GRU from a sequence of tokens', () => {
    // Does token 3 occur in the sequence?
    let s = 9;
    const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    const seqs = Array.from({ length: 120 }, () => Array.from({ length: 2 + Math.floor(u() * 5) }, () => Math.floor(u() * 5)));
    const y = seqs.map((q) => (q.includes(3) ? 1 : 0));
    const m = nn.sequential([nn.input([null, 1]), nn.embedding(5, 4), nn.gru(6), nn.dense(2)], { loss: 'crossEntropy', seed: 6 });
    m.fitSync(seqs, y, { optimizer: 'adam', learningRate: 0.05, epochs: 40, batchSize: 16 });
    expect(accuracy(y, m.predict(seqs))).toBeGreaterThan(0.95);
  });

  it('take one code per row or per step, and say so otherwise', () => {
    expect(() => nn.embedding(5, 3)(nn.input(2))).toThrow(/embedding: takes one code per row or per step, a last axis of 1; got \[2\]. Slice the categorical column out/);
    expect(() => nn.embedding(0, 3)).toThrow(/positive vocabulary size/);
    expect(nn.embedding(5, 3)(nn.input([null, 1])).shape).toEqual([null, 3]);
  });
});

describe('layer normalization', () => {
  it('passes checkGradients inside a recurrent model over ragged sequences', () => {
    const m = nn.sequential([nn.input([null, 3]), nn.layerNorm(), nn.gru(4, { returnSequences: true }), nn.layerNorm(), nn.lstm(2), nn.dense(1)], { seed: 8 });
    const seqs = [[[1, 2, 3], [0, -1, 2]], [[0.5, 0.1, -0.2]], [[3, 1, 0], [1, 1, 1], [0, 2, -2]]];
    expect(nn.checkGradients(m, seqs, [1, 0, -1], { perTensor: 4 }).maxRelativeError).toBeLessThan(1e-6);
  });
});
