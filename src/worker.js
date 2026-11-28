/**
 * A fitMany worker: nn's own, started as
 * `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`
 * so that bundlers build it into a worker file of its own.
 */
import { serveWorker } from './index.js';

serveWorker();
