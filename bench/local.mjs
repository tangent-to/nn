/**
 * `node --import ./bench/local.mjs …` resolves @tangent.to/grad, opt and
 * proba to the sources of the sibling checkouts (../grad/src/index.js, …)
 * instead of the installed bundles: to benchmark a change in grad before it
 * is released, and to profile with readable function names.
 */
import { existsSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));

registerHooks({
  resolve(specifier, context, next) {
    const m = /^@tangent\.to\/(grad|opt|proba)$/.exec(specifier);
    if (!m) return next(specifier, context);
    const file = `${root}${m[1]}/src/index.js`;
    if (!existsSync(file)) throw new Error(`bench --local: no checkout of ${m[1]} at ${file}`);
    return { url: pathToFileURL(file).href, shortCircuit: true };
  },
});
