/**
 * fitMany in browsers: Chromium, Firefox and WebKit, from a page's main
 * thread and from inside a module worker (a notebook kernel), with nn served
 * from another origin as a CDN serves it. Each context runs check.mjs: the
 * same fits in its own thread and in two workers, compared bit for bit.
 *
 *   PLAYWRIGHT=/path/to/node_modules/playwright/index.mjs node tests/runtimes/browsers.mjs
 *
 * Needs Playwright's browsers (`npx playwright install`). nn and its
 * dependencies are bundled into one file first, as a CDN's +esm build is.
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

await build({
  entryPoints: [join(root, 'src/index.js')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  outfile: join(dir, 'nn.js'), logLevel: 'error',
});
await build({
  entryPoints: [join(root, 'tests/runtimes/check.mjs')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  outfile: join(dir, 'check.js'), logLevel: 'error',
});

/** A static server for `dir`; `cors` adds the header a CDN sends. */
function serve(files, cors) {
  const server = createServer((req, res) => {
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
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

// nn and the check on one origin (the "CDN"), the page on another.
const cdn = await serve({}, true);
const cdnUrl = `http://127.0.0.1:${cdn.address().port}`;
const page = `<!doctype html><meta charset="utf-8"><script type="module">
  const run = async () => {
    const { default: nn } = await import('${cdnUrl}/nn.js');
    const { check } = await import('${cdnUrl}/check.js');
    return check(nn);
  };
  const inWorker = () => new Promise((resolve, reject) => {
    const src = "Promise.all([import('${cdnUrl}/nn.js'), import('${cdnUrl}/check.js')])" +
      ".then(([{ default: nn }, { check }]) => check(nn)).then((r) => postMessage(r), (e) => postMessage({ ok: false, report: 'error: ' + (e && e.stack || e) }));";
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
