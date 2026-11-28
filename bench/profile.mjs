/**
 * Where a workload spends its time: runs it under V8's sampling profiler and
 * prints the self time of the busiest functions, and the share of each
 * package (grad, nn, opt, proba), of the garbage collector and of the rest.
 *
 *   npm run bench:profile -- gru [--top 25] [--local]
 *
 * With --local, grad, opt and proba come from the sibling checkouts' sources,
 * so their functions have names.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const name = args.find((a, i) => !a.startsWith('--') && args[i - 1] !== '--top');
if (!name) throw new Error('usage: node bench/profile.mjs <workload> [--top n]');
const topAt = args.indexOf('--top');
const top = topAt >= 0 ? Number(args[topAt + 1]) : 20;

const dir = mkdtempSync(join(tmpdir(), 'nn-profile-'));
try {
  execFileSync(process.execPath, [...(args.includes('--local') ? ['--import', fileURLToPath(new URL('./local.mjs', import.meta.url))] : []), '--cpu-prof', '--cpu-prof-dir', dir, fileURLToPath(new URL('./one.mjs', import.meta.url)), name], { stdio: ['ignore', 'ignore', 'inherit'] });
  const file = readdirSync(dir).find((f) => f.endsWith('.cpuprofile'));
  const { nodes, samples, timeDeltas } = JSON.parse(readFileSync(join(dir, file), 'utf8'));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const self = new Map();
  samples.forEach((id, k) => self.set(id, (self.get(id) ?? 0) + (timeDeltas[k] ?? 0)));

  const where = (url) => {
    for (const pkg of ['grad', 'nn', 'opt', 'proba']) if (url.includes(`/${pkg}/src/`) || url.includes(`@tangent.to/${pkg}/`)) return pkg;
    return url ? 'other' : '';
  };
  const functions = new Map();
  const packages = new Map();
  let total = 0;
  for (const [id, us] of self) {
    const { callFrame: f } = byId.get(id);
    const pkg = f.functionName === '(garbage collector)' ? 'gc' : f.functionName === '(idle)' || f.functionName === '(program)' ? 'runtime' : where(f.url) || 'native';
    const key = `${f.functionName || '(anonymous)'}  ${f.url ? `${f.url.split('/').slice(-2).join('/')}:${f.lineNumber + 1}` : ''}`;
    functions.set(key, (functions.get(key) ?? 0) + us);
    packages.set(pkg, (packages.get(pkg) ?? 0) + us);
    total += us;
  }
  const pct = (us) => `${(100 * us / total).toFixed(1).padStart(5)}%`;
  console.log(`${name}: ${(total / 1e6).toFixed(1)} s sampled\n`);
  for (const [k, us] of [...packages].sort((a, b) => b[1] - a[1])) console.log(`${pct(us)}  ${k}`);
  console.log('');
  for (const [k, us] of [...functions].sort((a, b) => b[1] - a[1]).slice(0, top)) console.log(`${pct(us)}  ${k}`);
} finally {
  rmSync(dir, { recursive: true, force: true });
}
