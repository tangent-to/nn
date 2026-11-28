/** A worker of the application's own (fitMany's createWorker): it imports nn and its code, registers it, and serves. */
import nn, { serveWorker } from '../../src/index.js';
import { register } from './custom.mjs';

register(nn, nn.grad);
serveWorker();
