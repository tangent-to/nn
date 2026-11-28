/**
 * fitMany in Node and in Deno, from the main thread and from inside a worker
 * (worker_threads in Node, a Web Worker in Deno). Each runs check.mjs: the
 * same fits in its own thread and in two workers, compared bit for bit.
 *
 *   node tests/runtimes/runtime.mjs
 *   deno run -A tests/runtimes/runtime.mjs
 */
const isDeno = typeof globalThis.Deno !== 'undefined';
const here = import.meta.url;
const nnUrl = new URL('../../src/index.js', here).href;
const checkUrl = new URL('./check.mjs', here).href;

async function run() {
  const { default: nn } = await import(nnUrl);
  const grad = await import('@tangent.to/grad');
  const { check } = await import(checkUrl);
  const { register } = await import(new URL('./custom.mjs', here).href);
  return check(nn, { grad, register, setup: new URL('./setup-node.mjs', here).href });
}

const role = isDeno ? (globalThis.WorkerGlobalScope ? 'worker' : 'main') : ((await import('node:worker_threads')).isMainThread ? 'main' : 'worker');

if (role === 'worker') {
  const result = await run().catch((e) => ({ ok: false, report: `error: ${e?.stack || e}` }));
  if (isDeno) globalThis.postMessage(result);
  else (await import('node:worker_threads')).parentPort.postMessage(result);
} else {
  const runtime = isDeno ? `deno ${Deno.version.deno}` : `node ${process.version}`;
  const main = await run().catch((e) => ({ ok: false, report: `error: ${e?.stack || e}` }));
  const inWorker = await new Promise((resolve) => {
    if (isDeno) {
      const w = new Worker(here, { type: 'module' });
      w.onmessage = (e) => { resolve(e.data); w.terminate(); };
      w.onerror = (e) => { e.preventDefault(); resolve({ ok: false, report: `error: ${e.message}` }); };
    } else {
      import('node:worker_threads').then(({ Worker }) => {
        const w = new Worker(new URL(here));
        w.on('message', (r) => { resolve(r); w.terminate(); });
        w.on('error', (e) => resolve({ ok: false, report: `error: ${e.stack}` }));
      });
    }
  });
  console.log(`${runtime} main thread: ${main.ok ? 'ok' : 'FAIL'}, ${main.report}`);
  console.log(`${runtime} in a worker: ${inWorker.ok ? 'ok' : 'FAIL'}, ${inWorker.report}`);
  if (!main.ok || !inWorker.ok) {
    if (isDeno) Deno.exit(1);
    else process.exit(1);
  }
}
