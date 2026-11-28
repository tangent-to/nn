/**
 * fitMany in browsers: Chromium, Firefox and WebKit, from a page's main
 * thread and from inside a module worker (a notebook kernel), with nn served
 * from another origin as a CDN serves it. Each context runs check.mjs: the
 * same fits in its own thread and in two workers, compared bit for bit.
 *
 *   PLAYWRIGHT=/path/to/node_modules/playwright/index.mjs node tests/runtimes/browsers.mjs
 *
 * Needs Playwright's browsers (`npx playwright install`). Every package is
 * built into a file of its own that imports the others by URL, as jsDelivr's
 * +esm builds do, so nn and a custom layer share one copy of grad.
 */
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = fileURLToPath(new URL('../../', import.meta.url));
const playwright = await import(process.env.PLAYWRIGHT ? pathToFileURL(process.env.PLAYWRIGHT).href : 'playwright');
const dir = mkdtempSync(join(tmpdir(), 'nn-runtimes-'));


/** A request handler for `dir`, and `files` in memory; `cors` adds the header a CDN sends. */
function handler(files, cors) {
  return (req, res) => {
    const name = new URL(req.url, 'http://x').pathname.slice(1) || 'index.html';
    const body = files[name] ?? (() => { try { return readFileSync(join(dir, name)); } catch { return null; } })();
    if (body === null) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, {
      'content-type': name.endsWith('.html') ? 'text/html' : 'text/javascript',
      ...(cors ? { 'access-control-allow-origin': '*' } : {}),
    });
    res.end(body);
  };
}

function serve(files, cors) {
  const server = createServer(handler(files, cors));
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

// The packages, the check and the setup module on one origin (the "CDN"),
// the page on another.
const cdn = await serve({}, true);
const cdnUrl = `http://127.0.0.1:${cdn.address().port}`;
/** @tangent.to/x imports become the CDN's URL for x, left to the browser. */
const byUrl = {
  name: 'by-url',
  setup(b) {
    b.onResolve({ filter: /^@tangent\.to\/(grad|opt|proba|nn)$/ }, (a) => ({ path: `${cdnUrl}/${a.path.split('/')[1]}.js`, external: true }));
  },
};
const pkg = (name) => join(root, 'node_modules/@tangent.to', name, 'dist/index.js');
for (const [out, entry] of [['nn', join(root, 'src/index.js')], ['grad', pkg('grad')], ['opt', pkg('opt')], ['proba', pkg('proba')],
  ['check', join(root, 'tests/runtimes/check.mjs')], ['custom', join(root, 'tests/runtimes/custom.mjs')]]) {
  await build({
    entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
    outfile: join(dir, `${out}.js`), logLevel: 'error', plugins: [byUrl],
  });
}
const setupModule = `import nn from '${cdnUrl}/nn.js';
import * as grad from '${cdnUrl}/grad.js';
import { register } from '${cdnUrl}/custom.js';
register(nn, grad);`;
cdn.removeAllListeners('request');
cdn.on('request', handler({ 'setup.js': setupModule }, true));
const page = `<!doctype html><meta charset="utf-8"><script type="module">
  const run = async () => {
    const { default: nn } = await import('${cdnUrl}/nn.js');
    const grad = await import('${cdnUrl}/grad.js');
    const { check } = await import('${cdnUrl}/check.js');
    const { register } = await import('${cdnUrl}/custom.js');
    return check(nn, { grad, register, setup: '${cdnUrl}/setup.js' });
  };
  const inWorker = () => new Promise((resolve, reject) => {
    const src = "Promise.all([import('${cdnUrl}/nn.js'), import('${cdnUrl}/grad.js'), import('${cdnUrl}/check.js'), import('${cdnUrl}/custom.js')])" +
      // As a notebook kernel would: the setup module made from text, as a blob: URL, inside the worker.
      ".then(([{ default: nn }, grad, { check }, { register }]) => check(nn, { grad, register, setup: URL.createObjectURL(new Blob([" +
      ${JSON.stringify(JSON.stringify(setupModule))} + "], { type: 'text/javascript' })) }))" +
      ".then((r) => postMessage(r), (e) => postMessage({ ok: false, report: 'error: ' + (e && e.stack || e) }));";
    const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), { type: 'module' });
    w.onmessage = (e) => { resolve(e.data); w.terminate(); };
    w.onerror = (e) => reject(new Error(e.message || 'worker error'));
  });
  window.results = (async () => ({
    main: await run().catch((e) => ({ ok: false, report: 'error: ' + (e && e.stack || e) })),
    worker: await inWorker().catch((e) => ({ ok: false, report: 'error: ' + (e && e.message || e) })),
  }))();
</script>`;
const site = await serve({ 'index.html': page }, false);
const siteUrl = `http://127.0.0.1:${site.address().port}/`;

let failed = false;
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
      await tab.goto(siteUrl);
      const r = await tab.evaluate(() => window.results);
      for (const [where, res] of Object.entries(r)) {
        console.log(`${name.padEnd(8)} ${where === 'main' ? 'main thread' : 'in a worker'}: ${res.ok ? 'ok' : 'FAIL'}, ${res.report}`);
        if (!res.ok) failed = true;
      }
      if (errors.length) {
        console.log(`${name}: page errors: ${errors.join('; ')}`);
        failed = true;
      }
    } finally {
      await browser.close();
    }
  }
} finally {
  cdn.close();
  site.close();
  rmSync(dir, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
