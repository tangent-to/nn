/**
 * Authoring a model: the sequential API, shape errors that name the layer,
 * custom layers that reload, evaluate's metrics, and training checkpoints
 * that resume a run exactly.
 */
import { describe, expect, it } from 'vitest';
import { mul } from '@tangent.to/grad';
import nn from '../src/index.js';

let s = 2024;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const X = Array.from({ length: 60 }, () => [u(), u(), u()]);
const y = X.map(([a, b, c]) => Math.sin(2 * a) + b * c + 0.1 * u());

describe('sequential', () => {
  it('builds the model the functional API builds, and saves it the same way', () => {
    const seq = nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.1), nn.dense(1)], { seed: 4, loss: 'mse' });
    const x = nn.input(3);
    const fun = nn.model(x, nn.dense(1)(nn.dropout(0.1)(nn.dense(8, { activation: 'tanh' })(x))), { seed: 4, loss: 'mse' });
    expect(seq.toJSON()).toEqual(fun.toJSON());
    expect(seq.summary()).toBe(fun.summary());
    seq.fitSync(X, y, { epochs: 3, batchSize: 16 });
    fun.fitSync(X, y, { epochs: 3, batchSize: 16 });
    expect(seq.predict(X)).toEqual(fun.predict(X));
    expect(nn.fromJSON(JSON.parse(JSON.stringify(seq))).predict(X)).toEqual(seq.predict(X));
  });

  it('stacks recurrent layers over sequences', () => {
    const m = nn.sequential([nn.input([null, 2]), nn.gru(4, { returnSequences: true }), nn.lstm(3), nn.dense(1)], { seed: 1 });
    expect(m.summary()).toMatch(/gru_1 +gru +\[T×4\][\s\S]*lstm_1 +lstm +\[3\]/);
    expect(m.predict([[[1, 0], [0, 1]], [[0.5, 0.5]]])).toHaveLength(2);
  });

  it('says which item is wrong, and why', () => {
    expect(() => nn.sequential([nn.dense(3)])).toThrow(/at least one layer/);
    expect(() => nn.sequential([nn.dense(3), nn.dense(1)])).toThrow(/the first item must be nn.input\(shape\)/);
    const x = nn.input(3);
    expect(() => nn.sequential([x, nn.dense(4)(x)])).toThrow(/layer 1 is a tensor, not a layer. Pass the layer itself, nn.dense\(8\), not nn.dense\(8\)\(x\)/);
    expect(() => nn.sequential([nn.input(3), nn.dense(4), nn.gru(2)])).toThrow(/sequential: layer 2, gru: expects a sequence \[steps, features\] per row, got \[4\]/);
    expect(() => nn.sequential([nn.input([null, 2]), nn.flatten()])).toThrow(/layer 1, flatten: needs a fixed number of steps, got \[T × 2\]/);
  });
});

describe('shape errors name the layer', () => {
  it('by its given name when it has one', () => {
    expect(() => nn.gru(4, { name: 'encoder' })(nn.input(3))).toThrow(/^gru "encoder": expects a sequence/);
    expect(() => nn.slice(nn.input(3), 2, 2, { name: 'tail' })).toThrow(/^slice "tail": \[2, 4\) exceeds 3 features/);
    expect(() => nn.add([nn.input(3), nn.input(4)])).toThrow(/add: tensors must have the same shape; got \[3\] and \[4\]/);
  });

  it('when a layer computes another shape than it declared', () => {
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.lambda((v) => mul(v, v), { name: 'square' })(x)));
    expect(m.predict([[1, 2, 3]])).toHaveLength(1);
    const wide = nn.lambda((v) => v, { outputShape: [5], name: 'liar' })(x);
    const bad = nn.model(x, nn.dense(1)(wide));
    expect(() => bad.predict([[1, 2, 3]])).toThrow(/liar \(lambda\): computed \[1 × 3\] for a batch of 1, but declared \[5\] per row; give the lambda its outputShape/);
  });
});

/** A learned scale per feature: the smallest layer with parameters. */
class Scale extends nn.Layer {
  constructor(config = {}) {
    super('scale', { init: config.init ?? 1, name: config.name });
  }
  outputShape([shape]) {
    return shape.slice();
  }
  build([shape]) {
    const d = shape[shape.length - 1];
    return { s: { data: new Float64Array(d).fill(this.config.init), shape: [d] } };
  }
  compute(params, [x]) {
    return mul(x, params.s);
  }
}

describe('custom layers', () => {
  it('train, save, and reload once registered', () => {
    const m = nn.sequential([nn.input(3), new Scale({ init: 0.5 }), nn.dense(4, { activation: 'tanh' }), nn.dense(1)], { seed: 6 });
    m.fitSync(X, y, { optimizer: 'lbfgs', epochs: 20 });
    expect(Array.from(m.getParams()['scale_1/s'].data)).not.toEqual([0.5, 0.5, 0.5]);
    const json = JSON.parse(JSON.stringify(m));
    expect(json.format).toBe('nn/2');
    expect(() => nn.fromJSON(json)).toThrow(/unknown layer type "scale". A custom layer reloads once registered: nn.registerLayer\("scale"/);
    nn.registerLayer('scale', (config) => new Scale(config));
    expect(nn.fromJSON(json).predict(X)).toEqual(m.predict(X));
    expect(() => nn.registerLayer('dense', () => null)).toThrow(/"dense" is a built-in layer type/);
    nn.registerLayer('scale', () => nn.dense(1).layer);
    expect(() => nn.fromJSON(json)).toThrow(/must return a layer of that type/);
    nn.registerLayer('scale', (config) => new Scale(config));
  });

  it('a compute that returns the wrong thing is caught by name', () => {
    class Broken extends Scale {
      compute() {
        return 3;
      }
    }
    const x = nn.input(2);
    const m = nn.model(x, nn.dense(1)(new Broken({ name: 'broken' }).apply(x)));
    expect(() => m.predict([[1, 2]])).toThrow(/broken \(scale\): compute must return a grad Var, got number/);
  });
});

describe('evaluate', () => {
  it('returns the metrics fit logs, when asked', () => {
    const m = nn.sequential([nn.input(3), nn.dense(1)], { seed: 2, normalizeY: true });
    m.fitSync(X, y, { optimizer: 'lbfgs', epochs: 10 });
    const mae = (a, b) => a.reduce((t, v, i) => t + Math.abs(v - b[i]), 0) / a.length;
    const r = m.evaluate(X, y, { metrics: { mae } });
    expect(r.loss).toBe(m.evaluate(X, y));
    expect(r.mae).toBe(mae(y, m.predict(X)));
    const h = m.fitSync(X.slice(0, 40), y.slice(0, 40), { epochs: 1, validationData: [X.slice(40), y.slice(40)], metrics: { mae } });
    expect(h.mae[0]).toBe(m.evaluate(X.slice(40), y.slice(40), { metrics: { mae } }).mae);
  });

  it('fit refuses metrics without validation rows, and a split with validationData', () => {
    const m = nn.sequential([nn.input(3), nn.dense(1)], { seed: 2 });
    const mae = (a, b) => a.reduce((t, v, i) => t + Math.abs(v - b[i]), 0) / a.length;
    expect(() => m.fitSync(X, y, { epochs: 1, metrics: { mae } })).toThrow(/metrics are computed on validation rows/);
    expect(() => m.fitSync(X, y, { epochs: 1, validationSplit: 0.2, validationData: [X, y] })).toThrow(/both given/);
  });
});

describe('training checkpoints', () => {
  const mae = (a, b) => a.reduce((t, v, i) => t + Math.abs(v - b[i]), 0) / a.length;
  const build = () => nn.sequential([nn.input(3), nn.dense(8, { activation: 'tanh' }), nn.dropout(0.2), nn.dense(1)], { seed: 8, normalizeY: true });
  const options = () => ({
    optimizer: 'adam', learningRate: 0.02, epochs: 14, batchSize: 8, validationSplit: 0.25, metrics: { mae },
    callbacks: [nn.callbacks.earlyStopping({ patience: 50 }), nn.callbacks.learningRateScheduler((e, r) => (e % 4 === 0 ? r / 2 : r))],
  });

  /** Train with an abort after `stopAfter` epochs; the last checkpoint, through JSON. */
  function interrupted(model, opts, stopAfter) {
    const controller = new AbortController();
    let saved = null;
    const h = model.fitSync(X, y, {
      ...opts,
      signal: controller.signal,
      onEpochEnd: (epoch) => { if (epoch === stopAfter - 1) controller.abort(); },
      onCheckpoint: (ckpt) => { saved = JSON.stringify(ckpt); },
    });
    expect(h.stopped).toBe('aborted');
    return JSON.parse(saved);
  }

  it('a run stopped and resumed from a checkpoint ends where the uninterrupted run ends', () => {
    const straight = build();
    const hStraight = straight.fitSync(X, y, options());

    const first = build();
    const ckpt = interrupted(first, options(), 5);
    expect(ckpt.epoch).toBe(5);
    const resumed = nn.fromJSON(ckpt.model);
    const hResumed = resumed.fitSync(X, y, { ...options(), resume: ckpt });

    expect(resumed.getParams()).toEqual(straight.getParams());
    expect(hResumed).toEqual(hStraight);
    expect(resumed.predict(X, { samples: 3, seed: 1 })).toEqual(straight.predict(X, { samples: 3, seed: 1 }));
  });

  it('the same with L-BFGS, at a chunk boundary', () => {
    const make = () => nn.sequential([nn.input(3), nn.dense(6, { activation: 'tanh' }), nn.dense(1)], { seed: 3 });
    const opts = { optimizer: 'lbfgs', epochs: 60 };
    const straight = make();
    const hStraight = straight.fitSync(X, y, opts);
    const ckpt = interrupted(make(), opts, 2);
    const resumed = nn.fromJSON(ckpt.model);
    expect(resumed.fitSync(X, y, { ...opts, resume: ckpt })).toEqual(hStraight);
    expect(resumed.getParams()).toEqual(straight.getParams());
  });

  it('the same for a GRU over ragged sequences with dropout', () => {
    const seqs = Array.from({ length: 24 }, (_, i) => Array.from({ length: 1 + (i % 6) }, () => [u(), u()]));
    const ys = seqs.map((q) => q.reduce((a, [v, w]) => a + v * w, 0));
    const make = () => nn.sequential([nn.input([null, 2]), nn.dropout(0.1), nn.gru(5), nn.dense(1)], { seed: 12 });
    const opts = { optimizer: 'rmsprop', learningRate: 0.01, epochs: 6, batchSize: 5, clipNorm: 1 };
    const straight = make();
    const hStraight = straight.fitSync(seqs, ys, opts);
    const controller = new AbortController();
    let saved = null;
    make().fitSync(seqs, ys, { ...opts, signal: controller.signal, onEpochEnd: (e) => { if (e === 2) controller.abort(); }, onCheckpoint: (c) => { saved = JSON.stringify(c); } });
    const ckpt = JSON.parse(saved);
    const resumed = nn.fromJSON(ckpt.model);
    expect(resumed.fitSync(seqs, ys, { ...opts, resume: ckpt })).toEqual(hStraight);
    expect(resumed.getParams()).toEqual(straight.getParams());
  });

  it('a checkpoint written as early stopping fired resumes to the same end', () => {
    const make = () => nn.sequential([nn.input(3), nn.dense(1)], { seed: 5 });
    const opts = () => ({ optimizer: 'sgd', learningRate: 0.5, epochs: 40, batchSize: 60, callbacks: [nn.callbacks.earlyStopping({ patience: 2, minDelta: 1e-3 })] });
    const straight = make();
    const h = straight.fitSync(X, y, opts());
    expect(h.stopped).toMatch(/early stopping/);
    let last = null;
    make().fitSync(X, y, { ...opts(), onCheckpoint: (c) => { last = JSON.parse(JSON.stringify(c)); } });
    expect(last.stopped).toMatch(/early stopping/);
    const resumed = nn.fromJSON(last.model);
    expect(resumed.fitSync(X, y, { ...opts(), resume: last })).toEqual(h);
    expect(resumed.getParams()).toEqual(straight.getParams());
  });

  it('checkpointEvery spaces them, and the last epoch always has one', () => {
    const epochs = [];
    build().fitSync(X, y, { epochs: 7, checkpointEvery: 3, onCheckpoint: (c, e) => epochs.push([e, c.epoch]) });
    expect(epochs).toEqual([[2, 3], [5, 6], [6, 7]]);
    expect(() => build().fitSync(X, y, { checkpointEvery: 0, onCheckpoint: () => {} })).toThrow(/checkpointEvery must be a positive integer/);
  });

  it('refuses to resume on other data, with other settings, or from something else', () => {
    let ckpt = null;
    build().fitSync(X, y, { ...options(), epochs: 2, onCheckpoint: (c) => { ckpt = c; } });
    const again = () => nn.fromJSON(ckpt.model);
    const yOther = y.slice();
    yOther[7] += 1e-9;
    expect(() => again().fitSync(X, yOther, { ...options(), resume: ckpt })).toThrow(/the data differ from the checkpoint's/);
    expect(() => again().fitSync(X, y, { ...options(), batchSize: 16, resume: ckpt })).toThrow(/written with batchSize 8, this run has 16/);
    expect(() => again().fitSync(X, y, { ...options(), callbacks: [], resume: ckpt })).toThrow(/state for 2 callbacks, this run has 0/);
    expect(() => again().fitSync(X, y, { ...options(), callbacks: [{ onEpochEnd() {} }, {}], resume: ckpt })).toThrow(/callback 0 has saved state but no setState/);
    expect(() => again().fitSync(X, y, { resume: { format: 'x' } })).toThrow(/resume expects a checkpoint that fit passed to onCheckpoint/);
  });
});
