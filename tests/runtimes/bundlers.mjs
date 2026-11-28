/**
 * fitMany in applications built by Vite and webpack, in Chromium, Firefox
 * and WebKit. nn is installed from its packed tarball, as npm would install
 * it, with grad, opt and proba packed from the sibling repositories (the
 * versions it will be released with), and the application runs check.mjs twice: with nn's own worker (which
 * the bundler must find and build) and with a worker of the application's
 * own (`createWorker`) that imports a custom layer, a lambda and a loss.
 *
 * The pages are served with `Content-Security-Policy: worker-src 'self'`,
 * which forbids `blob:` workers: nn's fallback for a CDN cannot stand in
 * for the bundled worker, so a pass means the bundler built it.
 *
 *   PLAYWRIGHT=/path/to/playwright/index.mjs node tests/runtimes/bundlers.mjs
 *
 * Installs Vite and webpack into a temporary directory (network needed).
 */
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const playwright = await import(process.env.PLAYWRIGHT ? pathToFileURL(process.env.PLAYWRIGHT).href : 'playwright');
const dir = mkdtempSync(join(tmpdir(), 'nn-bundlers-'));
const sh = (cmd, args, cwd) => execFileSync(cmd, args, { cwd, stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf8' });

// The application.
const app = join(dir, 'app');
mkdirSync(join(app, 'src'), { recursive: true });
const pack = (from) => `file:${join(dir, sh('npm', ['pack', '--silent', '--pack-destination', dir], from).trim().split('\n').pop())}`;
const local = { '@tangent.to/nn': pack(root) };
for (const p of ['grad', 'opt', 'proba']) local[`@tangent.to/${p}`] = pack(join(root, '..', p));
writeFileSync(join(app, 'package.json'), JSON.stringify({
  name: 'app', private: true, type: 'module',
  dependencies: { ...local, vite: '^6.0.0', webpack: '^5.90.0' },
  overrides: local,
}));
for (const f of ['check.mjs', 'custom.mjs']) copyFileSync(join(root, 'tests/runtimes', f), join(app, 'src', f));
writeFileSync(join(app, 'src/main.js'), `import nn from '@tangent.to/nn';
import { check } from './check.mjs';
import { register } from './custom.mjs';

const failed = (e) => ({ ok: false, report: 'error: ' + (e && e.stack || e) });
window.results = (async () => ({
  "nn's worker": await check(nn).catch(failed),
  'its own worker': await check(nn, {
    grad: nn.grad,
    register,
    createWorker: () => new Worker(new URL('./fit-worker.js', import.meta.url), { type: 'module' }),
  }).catch(failed),
}))();
`);
writeFileSync(join(app, 'src/fit-worker.js'), `import nn, { serveWorker } from '@tangent.to/nn';
import { register } from './custom.mjs';

register(nn, nn.grad);
serveWorker();
`);
writeFileSync(join(app, 'index.html'), '<!doctype html><meta charset="utf-8"><script type="module" src="/src/main.js"></script>');
writeFileSync(join(app, 'vite.config.js'), "export default { logLevel: 'error', build: { target: 'es2022', outDir: 'dist-vite' } };\n");
writeFileSync(join(app, 'webpack.config.cjs'), `module.exports = {
  mode: 'production', entry: './src/main.js', target: 'web',
  output: { path: __dirname + '/dist-webpack', filename: 'main.js', publicPath: '/' },
  stats: 'errors-warnings',
};
`);
console.log('installing nn, grad, opt and proba from their tarballs, Vite and webpack…');
sh('npm', ['install', '--silent', '--no-audit', '--no-fund'], app);
const version = (p) => JSON.parse(readFileSync(join(app, 'node_modules', p, 'package.json'), 'utf8')).version;

const builds = {};
sh(join(app, 'node_modules/.bin/vite'), ['build'], app);
builds[`vite ${version('vite')}`] = join(app, 'dist-vite');
const webpackOut = sh(process.execPath, ['-e', `
  const webpack = require('webpack');
  webpack(require('./webpack.config.cjs'), (err, stats) => {
    if (err || stats.hasErrors()) { console.error(err || stats.toString('errors-only')); process.exit(1); }
    const w = stats.toJson('errors-warnings').warnings;
    console.log(JSON.stringify(w.map((x) => x.moduleName + ': ' + x.message.split('\\n')[0])));
  });`], app);
mkdirSync(join(app, 'dist-webpack'), { recursive: true });
writeFileSync(join(app, 'dist-webpack/index.html'), '<!doctype html><meta charset="utf-8"><script src="/main.js"></script>');
builds[`webpack ${version('webpack')}`] = join(app, 'dist-webpack');
const warnings = JSON.parse(webpackOut.trim().split('\n').pop());
if (warnings.length) console.log(`webpack warnings: ${warnings.join('; ')}`);

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.map': 'application/json' };
function serve(base) {
  const server = createServer((req, res) => {
    const name = new URL(req.url, 'http://x').pathname.slice(1) || 'index.html';
    let body;
    try {
      body = readFileSync(join(base, name));
    } catch {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { 'content-type': types[extname(name)] ?? 'application/octet-stream', 'content-security-policy': "worker-src 'self'" });
    res.end(body);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

let failed = false;
try {
  for (const [bundler, base] of Object.entries(builds)) {
    const files = readdirSync(base, { recursive: true }).filter((f) => f.endsWith('.js'));
    const server = await serve(base);
    try {
      for (const name of (process.env.BROWSERS ?? 'chromium,firefox,webkit').split(',')) {
        let browser;
        try {
          browser = await playwright[name].launch();
        } catch (e) {
          console.log(`${name.padEnd(8)} skipped: ${e.message.split('\n')[0]}`);
          continue;
        }
        try {
          const tab = await browser.newPage();
          const errors = [];
          tab.on('pageerror', (e) => errors.push(e.message));
          await tab.goto(`http://127.0.0.1:${server.address().port}/`);
          const r = await tab.evaluate(() => window.results);
          for (const [how, res] of Object.entries(r)) {
            console.log(`${bundler.padEnd(15)} ${name.padEnd(8)} ${how.padEnd(14)}: ${res.ok ? 'ok' : 'FAIL'}, ${res.report}`);
            if (!res.ok) failed = true;
          }
          if (errors.length) {
            console.log(`${bundler} ${name}: page errors: ${errors.join('; ')}`);
            failed = true;
          }
        } finally {
          await browser.close();
        }
      }
    } finally {
      server.close();
    }
    console.log(`${bundler.padEnd(15)} built ${files.length} scripts: ${files.join(', ')}`);
  }
} finally {
  if (!process.env.KEEP) rmSync(dir, { recursive: true, force: true });
  else console.log(`kept ${dir}`);
}
process.exit(failed ? 1 : 0);
