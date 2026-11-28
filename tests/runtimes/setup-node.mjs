/** fitMany's setup module for Node and Deno: nn from the sources, grad from node_modules. */
import nn from '../../src/index.js';
import * as grad from '@tangent.to/grad';
import { register } from './custom.mjs';

register(nn, grad);
