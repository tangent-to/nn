/**
 * Recurrent layers and sequence inputs.
 *
 * References: tests/references/rnn_reference.py runs every sequence ALONE
 * through PyTorch in float64 (outputs, and the gradient of
 * L = sum(weight · output) for every parameter); rnn_reference.R recomputes
 * the outputs with the equations written out in base R. Here the same
 * sequences go through nn as ONE padded, masked batch, which has to match.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { mul, sum, valueAndGrad, variable } from '@tangent.to/grad';
import nn from '../src/index.js';
import { Bidirectional, Recurrent } from '../src/layers/recurrent.js';
import { Dense } from '../src/layers/dense.js';
import { sequenceTensor } from '../src/model.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const { cases, trained } = load('rnn-cases.json');
const torch = load('rnn-torch.json').results;
const torchTrained = load('rnn-torch.json').trained;
const R = load('rnn-r.json').results;
const rTrained = load('rnn-r.json').trained;

const flat = (a) => [].concat(a).flatMap((v) => (Array.isArray(v) ? flat(v) : [v]));
const worst = (got, want) => {
  const a = flat(got);
  const b = flat(want);
  expect(a.length).toBe(b.length);
  let e = 0;
  for (let i = 0; i < b.length; i++) e = Math.max(e, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i])));
  return e;
};
const TOL = 1e-12;
const tensor = (t) => ({ data: Float64Array.from(t.data), shape: t.shape.slice() });

/** The case's layers, and its parameters keyed `layer<k>/<name>`. */
function layersOf(c) {
  const layers = c.layers.map((l) => {
    const cell = new Recurrent(l.cell, l.units, { returnSequences: l.returnSequences });
    return l.bidirectional ? new Bidirectional(cell) : cell;
  });
  if (c.head) layers.push(new Dense(c.head));
  const params = {};
  c.params.forEach((p, k) => {
    for (const [name, t] of Object.entries(p)) params[`layer${k}/${name}`] = tensor(t);
  });
  return { layers, params };
}

const own = (p, k) => Object.fromEntries(Object.entries(p)
  .filter(([key]) => key.startsWith(`layer${k}/`)).map(([key, v]) => [key.slice(`layer${k}/`.length), v]));

/** Run a batch of sequences through the stack: the output Var. */
function forward(layers, p, inputs) {
  let h = inputs.X;
  layers.forEach((layer, k) => {
    h = layer.compute(own(p, k), [h], { mask: inputs.mask ?? null, feed: inputs, training: false });
  });
  return h;
}

/** The weight tensor for a batch, zero at padded steps. */
function weightTensor(c, seqs, weights, steps) {
  const lastSeq = c.layers[c.layers.length - 1].returnSequences;
  const last = c.layers[c.layers.length - 1];
  const width = c.head ?? last.units * (last.bidirectional ? 2 : 1);
  const n = seqs.length;
  if (!lastSeq) return { data: Float64Array.from(weights.flat()), shape: [n, width] };
  const data = new Float64Array(n * steps * width);
  weights.forEach((w, i) => w.forEach((row, t) => data.set(row, (i * steps + t) * width)));
  return { data, shape: [n, steps, width] };
}

/** Objective and gradient of sum(weight · output) for these sequences as one batch. */
function objective(c, seqs, weights) {
  const { layers, params } = layersOf(c);
  const inputs = sequenceTensor(seqs, [null, c.features], 'test');
  inputs.weight = weightTensor(c, seqs, weights, inputs.X.shape[1]);
  // The reversal index the model's inputFeed builds: L − 1 − t, padding in place.
  const T = inputs.X.shape[1];
  inputs['nn/reverse'] = { data: Float64Array.from({ length: seqs.length * T }, (_, k) => {
    const L = seqs[Math.floor(k / T)].length;
    const t = k % T;
    return t < L ? L - 1 - t : t;
  }), shape: [seqs.length, T] };
  const f = (p, i) => sum(mul(forward(layers, p, i), i.weight));
  const vars = Object.fromEntries(Object.entries(params).map(([k, v]) => [k, variable(v)]));
  const out = forward(layers, vars, Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, variable(v)])));
  return { ...valueAndGrad(f)(params, inputs), out, steps: inputs.X.shape[1], masked: !!inputs.mask };
}

/** The valid outputs per sequence, out of a padded batch's output. */
function validOutputs(c, out, steps) {
  const lastSeq = c.layers[c.layers.length - 1].returnSequences;
  const width = out.shape[out.shape.length - 1];
  return c.lengths.map((L, i) => (lastSeq
    ? Array.from({ length: L }, (_, t) => Array.from(out.data.subarray((i * steps + t) * width, (i * steps + t + 1) * width)))
    : Array.from(out.data.subarray(i * width, (i + 1) * width))));
}

describe('recurrent layers against PyTorch and R (float64)', () => {
  it('has the same cases in all three fixtures', () => {
    expect(torch.map((r) => r.name)).toEqual(cases.map((c) => c.name));
    expect(R.map((r) => r.name)).toEqual(cases.map((c) => c.name));
  });

  cases.forEach((c, k) => {
    it(`${c.name}: one padded batch matches each sequence run alone`, () => {
      const { value, gradient, out, steps, masked } = objective(c, c.x, c.weight);
      expect(masked).toBe(new Set(c.lengths).size > 1);
      const outputs = validOutputs(c, out, steps);
      expect(worst(outputs, torch[k].output)).toBeLessThan(TOL);
      expect(worst(outputs, R[k].output)).toBeLessThan(TOL);
      expect(Math.abs(value - torch[k].objective) / (1 + Math.abs(torch[k].objective))).toBeLessThan(TOL);
      torch[k].grads.forEach((g, layer) => {
        for (const [name, ref] of Object.entries(g)) {
          expect(gradient[`layer${layer}/${name}`].shape).toEqual(ref.shape);
          expect(worst(Array.from(gradient[`layer${layer}/${name}`].data), ref.data)).toBeLessThan(TOL);
        }
      });
    });
  });
});

describe('padding changes nothing', () => {
  cases.forEach((c) => {
    it(`${c.name}: the batch's outputs and gradients are the sum of each sequence alone`, () => {
      const batch = objective(c, c.x, c.weight);
      const alone = c.x.map((seq, i) => objective({ ...c, lengths: [c.lengths[i]] }, [seq], [c.weight[i]]));
      // Outputs: bit for bit, a padded step never touches a real one.
      const batchOut = validOutputs(c, batch.out, batch.steps);
      alone.forEach((a, i) => expect(validOutputs({ ...c, lengths: [c.lengths[i]] }, a.out, a.steps)[0]).toEqual(batchOut[i]));
      // Gradients: the batch sums per-sequence contributions in another order.
      for (const key of Object.keys(batch.gradient)) {
        const summed = new Float64Array(batch.gradient[key].data.length);
        for (const a of alone) a.gradient[key].data.forEach((v, j) => { summed[j] += v; });
        expect(worst(Array.from(batch.gradient[key].data), Array.from(summed))).toBeLessThan(1e-13);
      }
    });
  });
});

/** A model over the case's stack, its parameters set from the fixture. */
function modelOf(c) {
  const x = nn.input([null, c.features]);
  let h = x;
  for (const l of c.layers) {
    const cell = nn[l.cell](l.units, { returnSequences: l.returnSequences });
    h = (l.bidirectional ? nn.bidirectional(cell) : cell)(h);
  }
  if (c.head) h = nn.dense(c.head)(h);
  const m = nn.model(x, h, { seed: 1 });
  const names = m.layers.map((l) => l.name);
  const params = {};
  c.params.forEach((p, k) => {
    for (const [name, t] of Object.entries(p)) params[`${names[k]}/${name}`] = t;
  });
  return m.setParams(params);
}

describe('sequence models', () => {
  const lastOnly = cases.filter((c) => !c.layers[c.layers.length - 1].returnSequences);

  lastOnly.forEach((c) => {
    it(`${c.name}: predict on ragged sequences matches PyTorch, before and after a save`, () => {
      const m = modelOf(c);
      const want = torch[cases.indexOf(c)].output;
      const last = c.layers[c.layers.length - 1];
      const width = c.head ?? last.units * (last.bidirectional ? 2 : 1);
      const got = m.predict(c.x);
      expect(worst(got, want)).toBeLessThan(TOL);
      const json = JSON.parse(JSON.stringify(m));
      expect(json.format).toBe('nn/2');
      const back = nn.fromJSON(json);
      expect(back.predict(c.x)).toEqual(got);
      expect(back.summary()).toBe(m.summary());
      // One at a time, as an app would call it.
      c.x.forEach((seq, i) => expect(back.predict([seq])).toEqual(width === 1 ? [got[i]] : [got[i]]));
    });
  });

  it('reads nested steps, single-number steps, and Float64Array steps', () => {
    const x = nn.input([null, 1]);
    const m = nn.model(x, nn.dense(1)(nn.gru(3)(x)), { seed: 4 });
    const a = m.predict([[0.5, -1, 2], [1]]);
    expect(m.predict([[[0.5], [-1], [2]], [[1]]])).toEqual(a);
    expect(m.predict([[Float64Array.of(0.5), Float64Array.of(-1), Float64Array.of(2)], [Float64Array.of(1)]])).toEqual(a);
  });

  it('a fixed number of steps pads shorter sequences and refuses longer ones', () => {
    const x = nn.input([4, 2]);
    const m = nn.model(x, nn.dense(1)(nn.lstm(3)(x)), { seed: 2 });
    const open = nn.fromJSON({ ...m.toJSON(), tensors: m.toJSON().tensors.map((t, i) => (i === 0 ? { ...t, shape: [null, 2] } : t)) });
    const seqs = [[[1, 0], [0, 1]], [[1, 1], [0, 0], [2, -1], [0.5, 0.5]]];
    expect(m.predict(seqs)).toEqual(open.predict(seqs));
    expect(() => m.predict([[[1, 0], [0, 1], [1, 1], [0, 0], [3, 3]]])).toThrow(/sequence 0 has 5 steps; the model takes at most 4/);
  });

  it('a dense layer applies at every step, and dropout on a sequence draws one mask per step', async () => {
    const x = nn.input([null, 3]);
    const perStep = nn.dense(5, { activation: 'tanh' })(x);
    const h = nn.gru(4)(nn.dropout(0.2)(perStep));
    const m = nn.model(x, nn.dense(1)(h), { seed: 9 });
    expect(perStep.shape).toEqual([null, 5]);
    expect(m.summary()).toContain('[T×5]');
    expect(m.summary()).toMatch(/sequences \[T×3\] in/);
    const seqs = Array.from({ length: 12 }, (_, i) => Array.from({ length: 1 + (i % 5) }, (_, t) => [Math.sin(i + t), t / 5, (i % 3) - 1]));
    const y = seqs.map((s) => s.length / 5);
    await m.fit(seqs, y, { epochs: 2, batchSize: 4 });
    const mc = m.predict(seqs, { samples: 4, seed: 3 });
    expect(mc.mean).toHaveLength(12);
    expect(mc.epistemic.some((v) => v > 0)).toBe(true);
  });

  it('learns a property of variable-length sequences: the sum of the steps', () => {
    let s = 12345;
    const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
    const seqs = Array.from({ length: 160 }, () => Array.from({ length: 1 + Math.floor((u() + 1) * 5) }, () => [u()]));
    const y = seqs.map((q) => q.reduce((a, [v]) => a + v, 0));
    const x = nn.input([null, 1]);
    const m = nn.model(x, nn.dense(1)(nn.gru(8)(x)), { seed: 7, normalizeY: true });
    const before = m.evaluate(seqs, y);
    m.fitSync(seqs, y, { optimizer: 'adam', learningRate: 0.02, epochs: 60, batchSize: 16 });
    const after = m.evaluate(seqs, y);
    expect(after).toBeLessThan(0.05 * before);
    // A sequence predicted alone gives what it gives inside the batch.
    const batch = m.predict(seqs.slice(0, 6));
    seqs.slice(0, 6).forEach((q, i) => expect(m.predict([q])[0]).toBe(batch[i]));
  });

  it('predict in chunks gives exactly what it gives in one batch, Monte Carlo draws included', () => {
    const xs = nn.input([null, 2]);
    const seqModel = nn.model(xs, nn.dense(1)(nn.gru(3)(nn.dropout(0.3)(xs))), { seed: 21 });
    const seqs = Array.from({ length: 9 }, (_, i) => Array.from({ length: 1 + (i % 4) }, (_, t) => [i / 9, t - 1]));
    const xv = nn.input(3);
    const mlp = nn.model(xv, nn.dense(2)(nn.dropout(0.2)(nn.dense(4, { activation: 'tanh' })(xv))), { seed: 22 });
    const rows = Array.from({ length: 9 }, (_, i) => [i, -i / 3, 1]);
    for (const [m, X] of [[seqModel, seqs], [mlp, rows]]) {
      expect(m.predict(X, { batchSize: 1 })).toEqual(m.predict(X, { batchSize: 100 }));
      expect(m.predict(X, { batchSize: 4 })).toEqual(m.predict(X));
      expect(m.predict(X, { samples: 3, seed: 5, batchSize: 2 })).toEqual(m.predict(X, { samples: 3, seed: 5 }));
    }
    expect(() => mlp.predict(rows, { batchSize: 0 })).toThrow(/batchSize must be a positive integer/);
  });

  it('checkGradients agrees with finite differences on a masked, stacked model', () => {
    const x = nn.input([null, 2]);
    const h = nn.lstm(3, { returnSequences: true })(nn.gru(4, { returnSequences: true })(x));
    const m = nn.model(x, nn.dense(1)(nn.gru(2)(h)), { seed: 11 });
    const seqs = [[[1, 0], [0.5, -1], [0, 2]], [[-1, 1]], [[0, 0], [1, 1]]];
    const { maxRelativeError } = nn.checkGradients(m, seqs, [0.5, -0.2, 1], { perTensor: 4 });
    expect(maxRelativeError).toBeLessThan(1e-6);
  });

  it('says what is wrong with a shape', () => {
    expect(() => nn.gru(4)(nn.input(3))).toThrow(/gru: expects a sequence \[steps, features\] per row, got \[3\]; declare the input with nn.input\(\[steps, features\]\)/);
    const x = nn.input([null, 2]);
    const other = nn.lambda((v) => v, { outputShape: [5, 3] })(x);
    expect(() => nn.model(x, other)).toThrow(/the output must be a vector per row, or per step of the input sequence; got \[5 × 3\] from an input of \[T × 2\]/);
    const m = nn.model(x, nn.dense(1)(nn.gru(3)(x)));
    expect(() => m.predict([[[1, 2], [3]]])).toThrow(/sequence 0, step 1 has 1 values, expected 2 values/);
    expect(() => m.predict([[]])).toThrow(/sequence 0 must be a non-empty array of steps/);
    expect(() => m.predict([[1, 2]])).toThrow(/sequence 0, step 0 has number, expected 2 values/);
    expect(() => m.predictGradient([[1, 2]])).toThrow(/not available for sequence inputs/);
    expect(() => nn.input([0, 2])).toThrow(/number of steps must be a positive integer, or null/);
    expect(() => nn.input([3, 2, 1])).toThrow(/expected a feature count or \[steps, features\]/);
    expect(() => nn.lstm(0)).toThrow(/lstm: needs a positive unit count/);
  });

  it('initializes like Keras: orthogonal recurrent blocks, the LSTM forget bias at 1', () => {
    const x = nn.input([null, 3]);
    const m = nn.model(x, nn.dense(1)(nn.lstm(4)(x)), { seed: 5 });
    const p = m.getParams();
    const U = p['lstm_1/U'];
    for (let g = 0; g < 4; g++) {
      for (let i = 0; i < 4; i++) {
        for (let k = 0; k < 4; k++) {
          let dot = 0;
          for (let j = 0; j < 4; j++) dot += U.data[i * 16 + g * 4 + j] * U.data[k * 16 + g * 4 + j];
          expect(dot).toBeCloseTo(i === k ? 1 : 0, 12);
        }
      }
    }
    expect(Array.from(p['lstm_1/b'].data)).toEqual([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
  });
});

describe('models saved by nn 0.1', () => {
  const { Xnew, models } = load('nn1-models.json');
  models.forEach(({ name, json, predict, summary }) => {
    it(`${name} reloads and predicts as it did, and still writes nn/1`, () => {
      const m = nn.fromJSON(json);
      expect(m.predict(Xnew)).toEqual(predict);
      expect(m.summary()).toBe(summary);
      expect(m.toJSON().format).toBe('nn/1');
    });
  });

  it('refuses a format newer than it reads, by name', () => {
    expect(() => nn.fromJSON({ format: 'nn/3' })).toThrow(/format nn\/3 is newer than this version of nn reads/);
  });
});

describe('targets at every step', () => {
  const modelOfTrained = (c) => {
    const m = nn.sequential([nn.input([null, c.features]), nn[c.cell](c.units, { returnSequences: true }), nn.dense(c.outputs)], { loss: c.loss, seed: 1 });
    const [rnn, head] = m.layers.map((l) => l.name);
    const params = {};
    for (const [k, t] of Object.entries(c.params[0])) params[`${rnn}/${k}`] = t;
    for (const [k, t] of Object.entries(c.params[1])) params[`${head}/${k}`] = t;
    return m.setParams(params);
  };

  trained.forEach((c, k) => {
    it(`${c.name}: the training objective over the real steps and its gradient match PyTorch and R`, () => {
      const m = modelOfTrained(c);
      const feed = m.targetFeed(m.inputFeed(c.x, 'test'), c.y, c.sampleWeight, 'test');
      const { value, gradient } = m.compiled('train')(m.params, feed);
      expect(Math.abs(value - torchTrained[k].objective)).toBeLessThan(1e-12);
      expect(Math.abs(value - rTrained[k].objective)).toBeLessThan(1e-12);
      const [rnn, head] = m.layers.map((l) => l.name);
      torchTrained[k].grads.forEach((g, layer) => {
        for (const [name, ref] of Object.entries(g)) {
          expect(worst(Array.from(gradient[`${[rnn, head][layer]}/${name}`].data), ref.data)).toBeLessThan(TOL);
        }
      });
    });
  });

  it('fit learns a value per step, predict returns one per real step, and a save keeps it', () => {
    // The running sum of a sequence, at every step.
    let s = 77;
    const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
    const seqs = Array.from({ length: 120 }, () => Array.from({ length: 1 + Math.floor((u() + 1) * 4) }, () => [u()]));
    const y = seqs.map((q) => { let acc = 0; return q.map(([v]) => (acc += v)); });
    const m = nn.sequential([nn.input([null, 1]), nn.gru(8, { returnSequences: true }), nn.dense(1)], { seed: 3, normalizeY: true });
    expect(m.summary()).toMatch(/1 per step out/);
    const before = m.evaluate(seqs, y);
    m.fitSync(seqs, y, { optimizer: 'adam', learningRate: 0.02, epochs: 40, batchSize: 16, validationSplit: 0.1 });
    expect(m.evaluate(seqs, y)).toBeLessThan(0.05 * before);
    const p = m.predict(seqs.slice(0, 5));
    p.forEach((row, i) => expect(row).toHaveLength(seqs[i].length));
    expect(m.predict([seqs[2]])[0]).toEqual(p[2]);
    const back = nn.fromJSON(JSON.parse(JSON.stringify(m)));
    expect(back.predict(seqs.slice(0, 5))).toEqual(p);
    const mc = m.predict(seqs.slice(0, 3), { samples: 2, seed: 1 });
    mc.mean.forEach((row, i) => expect(row).toHaveLength(seqs[i].length));
  });

  it('a class at every step, with weights per step and a missing label', () => {
    const seqs = [[[1, 0], [0, 1], [1, 1]], [[0, 0]], [[1, 0], [1, 0]]];
    const y = [[0, 1, 2], [1], [NaN, 0]];
    const w = [1, 2, [0, 1]];
    const m = nn.sequential([nn.input([null, 2]), nn.bidirectional(nn.lstm(3, { returnSequences: true })), nn.dense(3)], { loss: 'crossEntropy', seed: 4 });
    expect(Number.isFinite(m.evaluate(seqs, y, { sampleWeight: w }))).toBe(true);
    const probs = m.predict(seqs);
    expect(probs.map((r) => r.length)).toEqual([3, 1, 2]);
    probs.flat().forEach((r) => expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12));
    expect(nn.checkGradients(m, seqs, [[0, 1, 2], [1], [2, 0]], { perTensor: 4 }).maxRelativeError).toBeLessThan(1e-6);
  });

  it('says what is wrong with targets per step', () => {
    const m = nn.sequential([nn.input([null, 1]), nn.gru(2, { returnSequences: true }), nn.dense(1)]);
    expect(() => m.evaluate([[1, 2], [3]], [[1, 2], [3, 4]])).toThrow(/sequence 1 needs one target per step, 1; got 2/);
    expect(() => m.evaluate([[1, 2]], [[1, NaN]])).toThrow(/non-finite target NaN at sequence 0, step 1 with positive weight 1/);
    expect(() => m.evaluate([[1, 2]], [[1, 2]], { sampleWeight: [[1]] })).toThrow(/sampleWeight\[0\] has 1 weights for 2 steps/);
  });
});
