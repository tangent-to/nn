/**
 * Attention: multi-head self-attention, the transformer encoder block,
 * positional encoding and pooling over the steps.
 *
 * References: tests/references/attention_reference.py runs every sequence
 * ALONE through PyTorch's MultiheadAttention and TransformerEncoderLayer in
 * float64 (outputs, gradients of L = sum(weight · output));
 * attention_reference.R writes the same layers out in base R. nn runs the
 * sequences as ONE padded, masked batch.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mul, sum, valueAndGrad, variable } from '@tangent.to/grad';
import nn from '../src/index.js';
import { GlobalPool, MultiHeadAttention, PositionalEncoding, TransformerEncoder } from '../src/layers/attention.js';
import { Dense } from '../src/layers/dense.js';
import { sequenceTensor } from '../src/model.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { cases } = load('attention-cases.json');
const torch = load('attention-torch.json').results;
const R = load('attention-r.json').results;
const flat = (a) => [].concat(a).flatMap((v) => (Array.isArray(v) ? flat(v) : [v]));
const worst = (got, want) => {
  const a = flat(got);
  const b = flat(want);
  expect(a.length).toBe(b.length);
  return a.reduce((e, v, i) => Math.max(e, Math.abs(v - b[i]) / (1 + Math.abs(b[i]))), 0);
};
const TOL = 1e-12;
const tensor = (t) => ({ data: Float64Array.from(t.data), shape: t.shape.slice() });

function layerOf(spec) {
  switch (spec.kind) {
    case 'attention': return new MultiHeadAttention(spec.heads);
    case 'encoder': return new TransformerEncoder({ heads: spec.heads, ffDim: spec.ff, normFirst: spec.normFirst, activation: spec.activation });
    case 'positional': return new PositionalEncoding();
    case 'pool': return new GlobalPool({ mode: spec.mode });
    case 'dense': return new Dense(spec.units);
    default: throw new Error(spec.kind);
  }
}
const pooledCase = (c) => c.layers.some((l) => l.kind === 'pool');

/** Objective, gradient and output of these sequences as one padded batch. */
function batch(c, seqs, weights) {
  const layers = c.layers.map(layerOf);
  const params = {};
  c.params.forEach((p, k) => { for (const [name, t] of Object.entries(p)) params[`l${k}/${name}`] = tensor(t); });
  const own = (p, k) => Object.fromEntries(Object.entries(p).filter(([key]) => key.startsWith(`l${k}/`)).map(([key, v]) => [key.slice(`l${k}/`.length), v]));
  const inputs = sequenceTensor(seqs, [null, c.features], 'test');
  const [n, T] = inputs.X.shape;
  const width = weights[0].length && Array.isArray(weights[0][0]) ? weights[0][0].length : weights[0].length;
  if (pooledCase(c)) {
    inputs.weight = { data: Float64Array.from(weights.flat()), shape: [n, width] };
  } else {
    const data = new Float64Array(n * T * width);
    weights.forEach((w, i) => w.forEach((row, t) => data.set(row, (i * T + t) * width)));
    inputs.weight = { data, shape: [n, T, width] };
  }
  const run = (p, i) => {
    let h = i.X;
    layers.forEach((layer, k) => { h = layer.compute(own(p, k), [h], { mask: i.mask ?? null, feed: i, training: false }); });
    return h;
  };
  const { value, gradient } = valueAndGrad((p, i) => sum(mul(run(p, i), i.weight)))(params, inputs);
  const out = run(Object.fromEntries(Object.entries(params).map(([k, v]) => [k, variable(v)])),
    Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, variable(v)])));
  const valid = seqs.map((q, i) => (pooledCase(c)
    ? Array.from(out.data.subarray(i * width, (i + 1) * width))
    : q.map((_, t) => Array.from(out.data.subarray((i * T + t) * width, (i * T + t + 1) * width)))));
  return { value, gradient, valid };
}

describe('attention layers against PyTorch and R (float64)', () => {
  it('has the same cases in all three fixtures', () => {
    expect(torch.map((r) => r.name)).toEqual(cases.map((c) => c.name));
    expect(R.map((r) => r.name)).toEqual(cases.map((c) => c.name));
  });

  cases.forEach((c, k) => {
    it(`${c.name}: one padded batch matches each sequence alone`, () => {
      const { value, gradient, valid } = batch(c, c.x, c.weight);
      expect(worst(valid, torch[k].output)).toBeLessThan(TOL);
      expect(worst(valid, R[k].output)).toBeLessThan(TOL);
      expect(Math.abs(value - torch[k].objective) / (1 + Math.abs(torch[k].objective))).toBeLessThan(TOL);
      torch[k].grads.forEach((g, layer) => {
        for (const [name, ref] of Object.entries(g)) expect(worst(Array.from(gradient[`l${layer}/${name}`].data), ref.data)).toBeLessThan(TOL);
      });
    });

    it(`${c.name}: outputs bit for bit the same alone and padded, gradients the sum`, () => {
      const all = batch(c, c.x, c.weight);
      const alone = c.x.map((q, i) => batch(c, [q], [c.weight[i]]));
      alone.forEach((a, i) => expect(a.valid[0]).toEqual(all.valid[i]));
      for (const key of Object.keys(all.gradient)) {
        const summed = new Float64Array(all.gradient[key].data.length);
        for (const a of alone) a.gradient[key].data.forEach((v, j) => { summed[j] += v; });
        expect(worst(Array.from(all.gradient[key].data), Array.from(summed))).toBeLessThan(1e-13);
      }
    });
  });
});

describe('transformer models', () => {
  it('a pooled encoder stack predicts what PyTorch computes, before and after a save', () => {
    const k = cases.findIndex((c) => c.name === 'encoder_stacked_pooled');
    const c = cases[k];
    const m = nn.sequential([nn.input([null, c.features]), ...c.layers.map((l) => ({
      positional: () => nn.positionalEncoding(),
      encoder: () => nn.transformerEncoder({ heads: l.heads, ffDim: l.ff, normFirst: l.normFirst, activation: l.activation }),
      pool: () => nn.globalPool({ mode: l.mode }),
      dense: () => nn.dense(l.units),
    })[l.kind]())]);
    const names = m.layers.map((l) => l.name);
    const params = {};
    c.params.forEach((p, i) => { for (const [name, t] of Object.entries(p)) params[`${names[i]}/${name}`] = t; });
    m.setParams(params);
    const got = m.predict(c.x);
    expect(worst(got, torch[k].output)).toBeLessThan(TOL);
    const back = nn.fromJSON(JSON.parse(JSON.stringify(m)));
    expect(back.predict(c.x)).toEqual(got);
    expect(m.summary()).toMatch(/transformerEncoder_1 +transformerEncoder +\[T×4\]/);
  });

  it('learns a property of the whole sequence, with dropout in the blocks', () => {
    // The fraction of steps whose two features have the same sign.
    let s = 31;
    const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
    const seqs = Array.from({ length: 160 }, () => Array.from({ length: 2 + Math.floor((u() + 1) * 4) }, () => [u(), u(), 0, 0]));
    const y = seqs.map((q) => q.filter(([a, b]) => a * b > 0).length / q.length);
    const m = nn.sequential([
      nn.input([null, 4]), nn.positionalEncoding(),
      nn.transformerEncoder({ heads: 2, ffDim: 16, dropout: 0.05, normFirst: true }),
      nn.globalPool(), nn.dense(1),
    ], { seed: 5 });
    const before = m.evaluate(seqs, y);
    m.fitSync(seqs, y, { optimizer: 'adam', learningRate: 0.01, epochs: 60, batchSize: 16 });
    expect(m.evaluate(seqs, y)).toBeLessThan(0.25 * before);
    const batchPred = m.predict(seqs.slice(0, 5));
    seqs.slice(0, 5).forEach((q, i) => expect(m.predict([q])[0]).toBe(batchPred[i]));
  });

  it('checkGradients on a masked encoder with targets per step, dropout on', () => {
    const m = nn.sequential([nn.input([null, 4]), nn.transformerEncoder({ heads: 2, ffDim: 3, dropout: 0.2 }), nn.multiHeadAttention(1), nn.dense(1)], { seed: 2 });
    const seqs = [[[1, 0, 2, 1], [0, 1, -1, 0], [1, 1, 0, 0]], [[0.5, 0.2, 0, 1]], [[0, 2, 1, 1], [1, 0, 0, 2]]];
    const y = seqs.map((q) => q.map((r) => r[0] - r[1]));
    expect(nn.checkGradients(m, seqs, y, { perTensor: 3 }).maxRelativeError).toBeLessThan(1e-6);
  });

  it('says what is wrong', () => {
    expect(() => nn.multiHeadAttention(3)(nn.input([null, 4]))).toThrow(/3 heads do not divide 4 features/);
    expect(() => nn.transformerEncoder({ heads: 2, ffDim: 8 })(nn.input(4))).toThrow(/transformerEncoder: expects a sequence \[steps, features\] per row, got \[4\]/);
    expect(() => nn.transformerEncoder({ heads: 2 })).toThrow(/needs a positive ffDim/);
    expect(() => nn.transformerEncoder({ heads: 2, ffDim: 4, activation: 'swish' })).toThrow(/unknown activation "swish"/);
    expect(() => nn.globalPool({ mode: 'sum' })).toThrow(/mode is "mean" or "max"/);
    expect(nn.globalPool()(nn.input([null, 3])).shape).toEqual([3]);
  });
});
