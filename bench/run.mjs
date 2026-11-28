/**
 * The benchmark suite: every workload of bench/workloads.mjs in a process of
 * its own, its timings the median of `--repeat` runs, compared with
 * bench/baseline.json.
 *
 *   npm run bench                         all workloads, once each
 *   npm run bench -- gru transformer      some of them
 *   npm run bench -- --repeat 3           medians of three runs
 *   npm run bench -- --save               write the results as the new baseline
 *   npm run bench -- --local              grad, opt and proba from the sibling
 *                                         checkouts' sources (bench/local.mjs)
 *
 * Timings depend on the machine; the baseline records which one. The
 * fingerprint (the last training loss and a checksum of the predictions)
 * does not: the same code gives the same numbers, so a change in it means a
 * change in the arithmetic. An optimization that only reorders sums moves
 * it by rounding (reported, not failed); a drift above 1e-6 fails the run.
 * The reference tests (npm test) remain the check that the numbers are right.
 */
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { cpus, platform, release } from 'node:os';
import { fileURLToPath } from 'node:url';
import { WORKLOADS } from './workloads.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const BASELINE = here('./baseline.json');
const FAIL_DRIFT = 1e-6;

const args = process.argv.slice(2);
const flag = (k) => args.includes(k);
const repeatAt = args.indexOf('--repeat');
const repeat = repeatAt >= 0 ? Number(args[repeatAt + 1]) : 1;
const nodeArgs = flag('--local') ? ['--import', here('./local.mjs')] : [];
const names = args.filter((a, i) => !a.startsWith('--') && args[i - 1] !== '--repeat');
const chosen = names.length ? names : Object.keys(WORKLOADS);
for (const n of chosen) if (!WORKLOADS[n]) throw new Error(`unknown workload "${n}"; one of ${Object.keys(WORKLOADS).join(', ')}`);

const median = (v) => {
  const s = v.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const relative = (a, b) => Math.abs(a - b) / Math.max(1e-300, Math.abs(b));

const TIMED = ['trainMs', 'firstEpochMs', 'compileMs', 'predictMsPer1000', 'predictCompileMs', 'latencyMs', 'trainPeakRssMB', 'peakRssMB'];
const results = {};
for (const name of chosen) {
  const runs = [];
  for (let r = 0; r < repeat; r++) {
    const out = execFileSync(process.execPath, [...nodeArgs, here('./one.mjs'), name], { encoding: 'utf8', maxBuffer: 1 << 24 });
    runs.push(JSON.parse(out.trim().split('\n').at(-1)));
  }
  const first = runs[0];
  for (const r of runs) {
    if (r.fingerprint.loss !== first.fingerprint.loss || r.fingerprint.predictions !== first.fingerprint.predictions) {
      throw new Error(`${name}: two runs of the same code gave different numbers; the workload is not deterministic`);
    }
  }
  results[name] = { ...first, ...Object.fromEntries(TIMED.map((k) => [k, median(runs.map((r) => r[k]))])) };
  process.stderr.write(`${name} done\n`);
}

const baseline = existsSync(BASELINE) ? JSON.parse(readFileSync(BASELINE, 'utf8')) : null;
const fmt = (v, d = 1) => (v >= 100 ? v.toFixed(0) : v.toFixed(d));
const ratio = (now, then) => (then ? ` (${now / then >= 1 ? '+' : '−'}${Math.abs(100 * (now / then - 1)).toFixed(0)}%)` : '');

const header = ['workload', 'train ms/1000', 'compile ms', 'predict ms/1000', 'latency µs', 'peak MB', 'numbers'];
const rows = [header];
let failed = false;
for (const [name, r] of Object.entries(results)) {
  const b = baseline?.results?.[name];
  let numbers = 'new';
  if (b) {
    const drift = Math.max(relative(r.fingerprint.loss, b.fingerprint.loss), relative(r.fingerprint.predictions, b.fingerprint.predictions));
    numbers = drift === 0 ? 'identical' : `drift ${drift.toExponential(1)}`;
    if (drift > FAIL_DRIFT) { numbers += ' FAIL'; failed = true; }
  }
  rows.push([
    name,
    `${fmt(r.trainMs)}${r.trainUnit === '10 it' ? ' /10 it' : ''}${ratio(r.trainMs, b?.trainMs)}`,
    `${fmt(r.compileMs + r.predictCompileMs, 0)}`,
    `${fmt(r.predictMsPer1000)}${ratio(r.predictMsPer1000, b?.predictMsPer1000)}`,
    `${fmt(1000 * r.latencyMs)}`,
    `${fmt(r.peakRssMB, 0)}${ratio(r.peakRssMB, b?.peakRssMB)}`,
    numbers,
  ]);
}
const widths = header.map((_, j) => Math.max(...rows.map((r) => r[j].length)));
for (const r of rows) console.log(r.map((c, j) => (j === 0 ? c.padEnd(widths[j]) : c.padStart(widths[j]))).join('  '));
const machine = { dependencies: flag('--local') ? 'local sources' : 'installed', node: process.version, cpu: cpus()[0]?.model, cores: cpus().length, os: `${platform()} ${release()}` };
if (baseline) console.log(`\nbaseline: ${baseline.machine.cpu}, node ${baseline.machine.node}, ${baseline.date}${baseline.machine.cpu === machine.cpu ? '' : ' (another machine: compare the timings with care)'}`);

if (flag('--save')) {
  const merged = { date: new Date().toISOString().slice(0, 10), machine, repeat, results: { ...(baseline?.results ?? {}), ...results } };
  writeFileSync(BASELINE, `${JSON.stringify(merged, null, 2)}\n`);
  console.log(`saved ${BASELINE}`);
}
if (failed) {
  console.error(`\nA fingerprint moved by more than ${FAIL_DRIFT}: the arithmetic changed. Run npm test, and save a new baseline only if the change is intended.`);
  process.exit(1);
}
