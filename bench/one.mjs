/**
 * Run one workload and print its measurements as one line of JSON. Run by
 * bench/run.mjs in a process of its own, so the peak memory is this
 * workload's alone.
 *
 *   node bench/one.mjs <workload>
 */
import { WORKLOADS } from './workloads.mjs';

const name = process.argv[2];
if (!WORKLOADS[name]) throw new Error(`unknown workload "${name}"; one of ${Object.keys(WORKLOADS).join(', ')}`);

const median = (v) => {
  const s = v.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
// Every prediction, each with its own weight, so rows that sum to 1 (class
// probabilities) still give a number that moves when any of them does.
const flat = (v) => (Array.isArray(v) ? v.flatMap(flat) : [v]);
const checksum = (v) => flat(v).reduce((s, x, k) => s + x * ((k % 13) + 1), 0);

const { model, X, y, fit, rows } = WORKLOADS[name]();

// Training: the time of every epoch (a chunk of ten iterations for L-BFGS).
// The first includes compiling the plans for the batch shapes; the rest are
// the steady state.
const marks = [performance.now()];
const history = model.fitSync(X, y, { ...fit, onEpochEnd: () => { marks.push(performance.now()); } });
const epochMs = marks.slice(1).map((t, i) => t - marks[i]);
const steady = median(epochMs.slice(1));

const trainRssMB = process.resourceUsage().maxRSS / 1024;

// Prediction of every row: the first call compiles the forward plans, the
// second is the steady state. Then one row at a time (latency).
let t = performance.now();
const pred = model.predict(X);
const predictColdMs = performance.now() - t;
t = performance.now();
model.predict(X);
const predictAllMs = performance.now() - t;
// Latency: one row at a time, after 300 ms of warm-up so V8 has optimized
// the path, then the median of 15 groups of calls (about 50 ms each).
const one = [X[0]];
const callsIn = (ms) => {
  let calls = 0;
  const end = performance.now() + ms;
  while (performance.now() < end || calls < 3) { model.predict(one); calls++; }
  return calls;
};
const perGroup = Math.max(1, Math.round(callsIn(300) / 6));
const latencies = [];
for (let g = 0; g < 15; g++) {
  t = performance.now();
  for (let i = 0; i < perGroup; i++) model.predict(one);
  latencies.push((performance.now() - t) / perGroup);
}

const perRows = fit.optimizer === 'lbfgs' ? 1 : 1000 / rows;
console.log(JSON.stringify({
  workload: name,
  // L-BFGS: ms per ten iterations over the whole data; otherwise ms per 1000 rows.
  trainMs: steady * perRows,
  trainUnit: fit.optimizer === 'lbfgs' ? '10 it' : '1000 rows',
  firstEpochMs: epochMs[0],
  compileMs: Math.max(0, epochMs[0] - steady),
  predictMsPer1000: predictAllMs * 1000 / rows,
  predictCompileMs: Math.max(0, predictColdMs - predictAllMs),
  latencyMs: median(latencies),
  trainPeakRssMB: trainRssMB,
  peakRssMB: process.resourceUsage().maxRSS / 1024,
  epochs: history.epochs,
  fingerprint: { loss: history.loss.at(-1), predictions: checksum(pred) },
}));
