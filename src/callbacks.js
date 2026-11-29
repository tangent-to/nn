/**
 * Epoch callbacks. Each is an object with `onEpochEnd(epoch, logs, ctx)`,
 * where `logs` carries `loss`, `valLoss` when there is validation data, and
 * one key per metric, and `ctx` is `{ model, optimizerOptions, stop }`.
 *
 * A callback that keeps state across epochs implements `getState()` and
 * `setState(state)`, so a training checkpoint carries it and a resumed run
 * continues exactly; `getState` returns data (numbers, arrays, typed arrays).
 */

/**
 * Marks a built-in callback with its type and configuration, so a worker can
 * make the same one (fitMany) instead of asking the calling thread.
 * @internal
 */
export const BUILT_IN_CALLBACK = Symbol.for('@tangent.to/nn.builtinCallback');
/**
 * Marks a callback that keeps no state, which jobs may share (fitMany).
 * @internal
 */
export const STATELESS_CALLBACK = Symbol.for('@tangent.to/nn.statelessCallback');

/**
 * Stop when the monitored quantity has not improved by `minDelta` for
 * `patience` epochs, and put the best weights back unless told otherwise.
 * The monitored quantity is `valLoss` when there is validation data, else
 * `loss`, or the `monitor` key named. Make one per fit: it keeps state.
 * @param {Object} [options]
 * @param {number} [options.patience=10] - epochs without improvement before stopping
 * @param {number} [options.minDelta=0] - the least decrease that counts as one
 * @param {boolean} [options.restoreBest=true] - end with the best epoch's weights
 * @param {string} [options.monitor] - a key of the epoch's logs (`'loss'`,
 *   `'valLoss'`, a metric's name), lower is better
 * @returns {{ onEpochEnd: Function, onTrainEnd: Function, best: () => number, getState: () => Object, setState: (state: Object) => void }}
 *   a callback for `fit`'s `callbacks`; `best()` is the best value seen
 * @example
 * await model.fit(X, y, {
 *   epochs: 500, validationSplit: 0.2,
 *   callbacks: [nn.callbacks.earlyStopping({ patience: 20 })],
 * });
 */
export function earlyStopping({ patience = 10, minDelta = 0, restoreBest = true, monitor } = {}) {
  let best = Infinity;
  let bestParams = null;
  let wait = 0;
  return {
    [BUILT_IN_CALLBACK]: { type: 'earlyStopping', config: { patience, minDelta, restoreBest, monitor } },
    onEpochEnd(epoch, logs, ctx) {
      const key = monitor ?? (logs.valLoss !== undefined ? 'valLoss' : 'loss');
      const v = logs[key];
      if (v === undefined) return;
      if (v < best - minDelta) {
        best = v;
        wait = 0;
        if (restoreBest) bestParams = ctx.model.getParams();
      } else if (++wait >= patience) {
        ctx.stop(`early stopping at epoch ${epoch}: no improvement in ${key} for ${patience} epochs`);
      }
    },
    onTrainEnd(ctx) {
      if (restoreBest && bestParams) ctx.model.setParams(bestParams);
    },
    best: () => best,
    getState: () => ({ best, wait, bestParams }),
    setState(state) {
      ({ best, wait, bestParams } = state);
    },
  };
}

/**
 * A learning-rate schedule: at the end of each epoch, `fn(epoch, currentRate)`
 * returns the rate for `epoch`, the next one (counted from 0, so the first
 * call is `fn(1, learningRate)`). `fn` is a pure function of its arguments,
 * so one schedule may serve several fits at once.
 * @param {(epoch: number, rate: number) => number} fn
 * @returns {{ onEpochEnd: Function }} a callback for `fit`'s `callbacks`
 * @example
 * nn.callbacks.learningRateScheduler((epoch, rate) => (epoch % 50 === 0 ? rate / 2 : rate));
 */
export function learningRateScheduler(fn) {
  return {
    [STATELESS_CALLBACK]: true,
    onEpochEnd(epoch, _logs, ctx) {
      ctx.optimizerOptions.learningRate = fn(epoch + 1, ctx.optimizerOptions.learningRate);
    },
  };
}

/**
 * Keep the parameters of the best epoch by `monitor` (default `valLoss`, else
 * `loss`), without stopping or restoring: `getBest()` returns them, for
 * `model.setParams(best.params)`. Make one per fit: it keeps state.
 * @param {Object} [options]
 * @param {string} [options.monitor] - a key of the epoch's logs, lower is better
 * @returns {{ onEpochEnd: Function, getBest: () => { metric: number, params: Object<string, { data: Float64Array, shape: number[] }>|null, epoch: number }, getState: () => Object, setState: (state: Object) => void }}
 *   a callback for `fit`'s `callbacks`; `getBest().epoch` counts from 0
 */
export function modelCheckpoint({ monitor } = {}) {
  let best = Infinity;
  let params = null;
  let epoch = -1;
  return {
    [BUILT_IN_CALLBACK]: { type: 'modelCheckpoint', config: { monitor } },
    onEpochEnd(e, logs, ctx) {
      const key = monitor ?? (logs.valLoss !== undefined ? 'valLoss' : 'loss');
      if (logs[key] !== undefined && logs[key] < best) {
        best = logs[key];
        params = ctx.model.getParams();
        epoch = e;
      }
    },
    getBest: () => ({ metric: best, params, epoch }),
    getState: () => ({ best, params, epoch }),
    setState(state) {
      ({ best, params, epoch } = state);
    },
  };
}
