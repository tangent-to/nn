/**
 * The standing benchmark workloads: the models nn is used for, at sizes that
 * run in seconds. Every workload is deterministic (its own data generator,
 * a fixed model seed), so its fingerprint, the last training loss and the sum
 * of its predictions, is the same number on every run of the same code.
 *
 * A workload returns { model, X, y, fit, rows } where `rows` counts what an
 * epoch processes (rows or sequences), for the per-1000 rates.
 */
import nn from '../src/index.js';

/** A small linear congruential generator in [-1, 1): the same data in every runtime. */
function uniform(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
}

function table(n, d, seed) {
  const u = uniform(seed);
  return Array.from({ length: n }, () => Array.from({ length: d }, u));
}

function sequences(n, F, lengths, seed) {
  const u = uniform(seed);
  return Array.from({ length: n }, (_, i) => Array.from({ length: lengths(i) }, () => Array.from({ length: F }, u)));
}

/** A smooth nonlinear target of a row, so training has something to fit. */
const target = (r) => Math.sin(r[0] * 2) + r[1] * r[2] - 0.5 * r[3] ** 2 + 0.1 * r.reduce((a, b) => a + b, 0);

export const WORKLOADS = {
  /** ds's MLPRegressor defaults: one hidden layer of 2·F relu units, adam, batch 32. */
  'tabular-regression': () => {
    const X = table(2000, 8, 1);
    const x = nn.input(8);
    const model = nn.model(x, nn.dense(1)(nn.dense(16, { activation: 'relu' })(x)), { normalizeY: true, seed: 1 });
    return { model, X, y: X.map(target), fit: { optimizer: 'adam', learningRate: 0.01, batchSize: 32, epochs: 4 }, rows: X.length };
  },

  /** A wider network with dropout: two hidden layers of 64. */
  'tabular-deep': () => {
    const X = table(2000, 20, 2);
    const x = nn.input(20);
    let h = x;
    for (let k = 0; k < 2; k++) h = nn.dropout(0.1)(nn.dense(64, { activation: 'relu' })(h));
    const model = nn.model(x, nn.dense(1)(h), { normalizeY: true, seed: 2 });
    return { model, X, y: X.map(target), fit: { optimizer: 'adam', learningRate: 0.005, batchSize: 64, epochs: 4 }, rows: X.length };
  },

  /** The small full-batch problem of ds's examples: 340 rows, L-BFGS. */
  'tabular-lbfgs': () => {
    const X = table(340, 8, 3);
    const x = nn.input(8);
    const model = nn.model(x, nn.dense(1)(nn.dense(16, { activation: 'tanh' })(x)), { normalizeY: true, seed: 3 });
    // An "epoch" is a chunk of ten L-BFGS iterations; tol 0 runs all of them.
    return { model, X, y: X.map(target), fit: { optimizer: 'lbfgs', epochs: 60, tol: 0 }, rows: X.length };
  },

  /** Three classes, softmax cross-entropy. */
  classification: () => {
    const X = table(2000, 10, 4);
    const y = X.map((r) => (target(r) > 0.3 ? 2 : target(r) > -0.3 ? 1 : 0));
    const model = nn.sequential([nn.input(10), nn.dense(32, { activation: 'relu' }), nn.dense(3)], { loss: 'crossEntropy', seed: 4 });
    return { model, X, y, fit: { optimizer: 'adam', learningRate: 0.01, batchSize: 32, epochs: 4 }, rows: X.length };
  },

  /** GRU of 64 units over 100 steps of 10 features. */
  gru: () => {
    const X = sequences(256, 10, () => 100, 5);
    const model = nn.sequential([nn.input([null, 10]), nn.gru(64), nn.dense(1)], { seed: 5 });
    return { model, X, y: X.map((q) => q[0][0] + q[q.length - 1][1]), fit: { optimizer: 'adam', batchSize: 32, epochs: 3 }, rows: X.length };
  },

  /** The same GRU on lengths 50 to 100: padding and the mask. */
  'gru-ragged': () => {
    const X = sequences(256, 10, (i) => 50 + (i % 51), 6);
    const model = nn.sequential([nn.input([null, 10]), nn.gru(64), nn.dense(1)], { seed: 6 });
    return { model, X, y: X.map((q) => q[0][0] + q[q.length - 1][1]), fit: { optimizer: 'adam', batchSize: 32, epochs: 3 }, rows: X.length };
  },

  lstm: () => {
    const X = sequences(256, 10, () => 100, 7);
    const model = nn.sequential([nn.input([null, 10]), nn.lstm(64), nn.dense(1)], { seed: 7 });
    return { model, X, y: X.map((q) => q[0][0] + q[q.length - 1][1]), fit: { optimizer: 'adam', batchSize: 32, epochs: 3 }, rows: X.length };
  },

  /** A bidirectional GRU of 32 with a target at every step, lengths 20 to 50. */
  'bigru-per-step': () => {
    const X = sequences(256, 6, (i) => 20 + (i % 31), 8);
    const model = nn.sequential([nn.input([null, 6]), nn.bidirectional(nn.gru(32, { returnSequences: true })), nn.dense(1)], { seed: 8 });
    const y = X.map((q) => q.map((r, t) => r[0] - (q[t - 1]?.[1] ?? 0)));
    return { model, X, y, fit: { optimizer: 'adam', batchSize: 32, epochs: 3 }, rows: X.length };
  },

  /** A transformer encoder block of width 16 over 50 steps, mean-pooled. */
  transformer: () => {
    const X = sequences(256, 16, () => 50, 9);
    const model = nn.sequential([
      nn.input([null, 16]), nn.positionalEncoding(), nn.transformerEncoder({ heads: 2, ffDim: 32 }), nn.globalPool(), nn.dense(1),
    ], { seed: 9 });
    return { model, X, y: X.map((q) => q[0][0] - q[q.length - 1][1]), fit: { optimizer: 'adam', batchSize: 32, epochs: 3 }, rows: X.length };
  },
};
