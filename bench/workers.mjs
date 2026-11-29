/**
 * Data-parallel fit: the steady epoch time of workloads with `workers` 1, 2
 * and 4 (and the batch sizes given), each run in a process of its own, and
 * the weights' largest difference from one thread, relative to the largest
 * weight.
 *
 *   node bench/workers.mjs                          gru, lstm, transformer
 *   node bench/workers.mjs gru --batch 32,128 --workers 1,2,4,8 --repeat 3
 *
 * With --repeat, the configurations take turns, and each reports its median.
 */
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { WORKLOADS } from './workloads.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);

if (args[0] === '--one') {
  // One run: `--one <workload> <workers> <batchSize>`.
  const [, name, workers, batchSize] = args;
  const { model, X, y, fit } = WORKLOADS[name]();
  const marks = [performance.now()];
  const epochs = 4;
  await model.fit(X, y, { ...fit, epochs, batchSize: Number(batchSize), workers: Number(workers), onEpochEnd: () => { marks.push(performance.now()); } });
  const ms = marks.slice(1).map((t, i) => t - marks[i]).slice(1).sort((a, b) => a - b);
  console.log(JSON.stringify({ epochMs: ms[ms.length >> 1], firstMs: marks[1] - marks[0], params: Object.fromEntries(Object.entries(model.getParams()).map(([k, v]) => [k, { data: Array.from(v.data) }])) }));
} else {
  const names = args.filter((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--'));
  const median = (v) => v.slice().sort((a, b) => a - b)[v.length >> 1];
  const counts = opt('--workers', '1,2,4').split(',').map(Number);
  const batches = opt('--batch', '32').split(',').map(Number);
  const repeat = Number(opt('--repeat', 1));
  const here = fileURLToPath(import.meta.url);
  const distance = (A, B) => {
    let d = 0, m = 0;
    for (const k of Object.keys(B)) {
      for (let i = 0; i < B[k].data.length; i++) {
        d = Math.max(d, Math.abs(A[k].data[i] - B[k].data[i]));
        m = Math.max(m, Math.abs(B[k].data[i]));
      }
    }
    return d / m;
  };
  console.log('workload      batch  workers  epoch ms  speedup  first epoch ms  difference');
  for (const name of names.length ? names : ['gru', 'lstm', 'transformer']) {
    for (const batch of batches) {
      const runs = counts.map(() => []);
      for (let r = 0; r < repeat; r++) {
        counts.forEach((workers, c) => {
          runs[c].push(JSON.parse(execFileSync(process.execPath, [here, '--one', name, String(workers), String(batch)], { encoding: 'utf8' }).trim().split('\n').at(-1)));
        });
      }
      const base = median(runs[0].map((r) => r.epochMs));
      counts.forEach((workers, c) => {
        const r = runs[c][0];
        const epochMs = median(runs[c].map((x) => x.epochMs));
        const firstMs = median(runs[c].map((x) => x.firstMs));
        console.log(`${name.padEnd(13)} ${String(batch).padStart(5)}  ${String(workers).padStart(7)}  ${epochMs.toFixed(0).padStart(8)}  ${(base / epochMs).toFixed(2).padStart(7)}` +
          `  ${firstMs.toFixed(0).padStart(14)}  ${distance(r.params, runs[0][0].params).toExponential(1).padStart(10)}`);
      });
    }
  }
}
