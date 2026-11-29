/**
 * A model as data: the same predictions after a JSON round trip, and the
 * lambda layer's limit stated.
 */
import { describe, expect, it } from 'vitest';
import { mul } from '@tangent.to/grad';
import nn from '../src/index.js';
import { linearData } from './_data.js';

const { X, y } = linearData(60);

describe('toJSON / fromJSON', () => {
  it('round-trips branches, concrete dropout, a Gaussian head and normalizeY', async () => {
    const x = nn.input(3);
    const a = nn.concreteDropout(nn.dense(4, { activation: 'relu' }))(nn.slice(x, 0, 2));
    const b = nn.dense(2)(nn.slice(x, 2, 1));
    const m = nn.model(x, nn.dense(2)(nn.concat([a, b])), { loss: 'gaussianNLL', normalizeY: true, seed: 8 });
    await m.fit(X, y, { epochs: 5, learningRate: 0.01 });
    const json = JSON.parse(JSON.stringify(m));
    expect(json.format).toBe('nn/1');
    const again = nn.fromJSON(json);
    expect(again.predict(X.slice(0, 5))).toEqual(m.predict(X.slice(0, 5)));
    expect(again.predict(X.slice(0, 5), { returnStd: true }).std).toEqual(m.predict(X.slice(0, 5), { returnStd: true }).std);
    expect(again.summary()).toBe(m.summary());
    expect(JSON.stringify(again)).toBe(JSON.stringify(m));
  });

  it('a lambda layer reloads only once its function is registered', () => {
    const x = nn.input(3);
    const double = (v) => mul(v, 2);
    const m = nn.model(x, nn.dense(1)(nn.lambda(double)(x)), { seed: 1 });
    const json = JSON.parse(JSON.stringify(m));
    expect(() => nn.fromJSON(json)).toThrow(/registered with nn.registerLambda/);
    nn.registerLambda('double', double);
    expect(nn.fromJSON(json).predict(X.slice(0, 2))).toEqual(m.predict(X.slice(0, 2)));
  });

  it('a lambda saves the name its function was registered under, not the function\'s own (a minifier renames it)', () => {
    const s = (v) => mul(v, 3); // as a minifier would name it
    nn.registerLambda('triple', s);
    const x = nn.input(3);
    const m = nn.model(x, nn.dense(1)(nn.lambda(s)(x)), { seed: 1 });
    const json = JSON.parse(JSON.stringify(m));
    expect(json.layers.find((l) => l.type === 'lambda').config.fnName).toBe('triple');
    expect(nn.fromJSON(json).predict(X.slice(0, 2))).toEqual(m.predict(X.slice(0, 2)));
  });

  it('a function activation saves by its registered name, and refuses to save without one', () => {
    const x = nn.input(3);
    const softsign = (v) => nn.grad.div(v, nn.grad.add(1, nn.grad.sqrt(nn.grad.square(v))));
    const m = nn.model(x, nn.dense(1)(nn.dense(4, { activation: softsign })(x)), { seed: 1 });
    expect(() => JSON.stringify(m)).toThrow(/activation is a function.*nn.registerLambda/);
    nn.registerLambda('softsign', softsign);
    const json = JSON.parse(JSON.stringify(m));
    expect(json.format).toBe('nn/2');
    expect(json.layers.find((l) => l.type === 'dense').config.activation).toEqual({ lambda: 'softsign' });
    expect(nn.fromJSON(json).predict(X.slice(0, 3))).toEqual(m.predict(X.slice(0, 3)));
    const unknown = structuredClone(json);
    unknown.layers.find((l) => l.type === 'dense').config.activation = { lambda: 'nope' };
    expect(() => nn.fromJSON(unknown)).toThrow(/activation "nope" registered with nn.registerLambda/);
  });

  it('a custom loss must be passed back in', () => {
    const x = nn.input(3);
    const custom = Object.assign((yp, yt, w) => nn.losses.mse(yp, yt, w), { head: 'mean', outputs: (m) => m });
    const m = nn.model(x, nn.dense(1)(x), { loss: custom });
    const json = JSON.parse(JSON.stringify(m));
    expect(() => nn.fromJSON(json)).toThrow(/custom loss/);
    expect(nn.fromJSON(json, { loss: custom }).predict(X.slice(0, 1))).toEqual(m.predict(X.slice(0, 1)));
  });
});
