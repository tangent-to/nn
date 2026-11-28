/**
 * A loss reloads as the loss the model was trained with: huber's delta and
 * studentTNLL's nu are saved (nn 0.1.x reloaded the defaults), and a custom
 * loss registered with registerLoss reloads by name. fitMany relies on it:
 * a worker rebuilds the model from its JSON.
 */
import { describe, expect, it } from 'vitest';
import { square, sub } from '@tangent.to/grad';
import nn from '../src/index.js';

const X = [[0], [1], [2], [3], [4]];
const y = [0, 1, 5, 3, -2];
const reload = (m) => nn.fromJSON(JSON.parse(JSON.stringify(m)));

describe('saving a loss', () => {
  it('keeps the arguments of huber and studentTNLL, and writes nn/2 for them', () => {
    for (const [loss, width, args] of [[nn.losses.huber(0.1), 1, [0.1]], [nn.losses.studentTNLL({ nu: 7 }), 2, [{ nu: 7 }]]]) {
      const x = nn.input(1);
      const m = nn.model(x, nn.dense(width)(x), { loss, seed: 1 });
      const json = m.toJSON();
      expect(json.format).toBe('nn/2');
      expect(json.options.lossArgs).toEqual(args);
      expect(reload(m).evaluate(X, y)).toBe(m.evaluate(X, y));
    }
  });

  it('writes no arguments, and nn/1, for the defaults', () => {
    const x = nn.input(1);
    const m = nn.model(x, nn.dense(1)(x), { loss: nn.losses.huber(), seed: 1 });
    expect(m.toJSON().format).toBe('nn/1');
    expect(m.toJSON().options.lossArgs).toBeUndefined();
  });

  it('reloads a registered custom loss by name, and refuses a built-in name', () => {
    nn.registerLoss('quarticTest', (p, t, w) => nn.losses.weightedMean(square(square(sub(p, t))), w));
    const x = nn.input(1);
    const m = nn.model(x, nn.dense(1)(x), { loss: 'quarticTest', seed: 2 });
    m.fitSync(X, y, { epochs: 3 });
    expect(m.toJSON().options.loss).toBe('quarticTest');
    expect(reload(m).evaluate(X, y)).toBe(m.evaluate(X, y));
    expect(() => nn.registerLoss('mse', () => null)).toThrow(/"mse" is a built-in loss/);
    expect(() => nn.model(x, nn.dense(1)(x), { loss: 'nope' })).toThrow(/unknown loss "nope".*registerLoss/);
  });

  it('trains with an unregistered function loss, which reloads only when given', () => {
    const fn = (p, t, w) => nn.losses.weightedMean(square(sub(p, t)), w);
    const x = nn.input(1);
    const m = nn.model(x, nn.dense(1)(x), { loss: fn, seed: 3 });
    m.fitSync(X, y, { epochs: 3 });
    expect(m.toJSON().options.loss).toBeNull();
    expect(() => reload(m)).toThrow(/unregistered custom loss/);
    expect(nn.fromJSON(JSON.parse(JSON.stringify(m)), { loss: fn }).evaluate(X, y)).toBe(m.evaluate(X, y));
  });
});
