/** A setup module of the other kind, for Node and Deno: it imports nn and grad itself, from the same places the calling thread does. */
import nn from '../../src/index.js';
import * as grad from '@tangent.to/grad';
import { register } from './custom.mjs';

register(nn, grad);
