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
 * Stop when the monitored quantity has not improved by `minDelta` for
 * `patience` epochs, and put the best weights back unless told otherwise.
 * The monitored quantity is `valLoss` when there is validation data, else
 * `loss`, or the `monitor` key named.
 */
/**
 * Marks a built-in callback with its type and configuration, so a worker can
 * make the same one (fitMany) instead of asking the calling thread. @private
 */
export const BUILT_IN_CALLBACK = Symbol.for('@tangent.to/nn.builtinCallback');
/** Marks a callback that keeps no state, which jobs may share (fitMany). @private */
export const STATELESS_CALLBACK = Symbol.for('@tangent.to/nn.statelessCallback');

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
 * A learning-rate schedule: `fn(epoch, currentRate) => rate`, read by the
 * next step. `fn` is a pure function of its arguments, so one schedule may
 * serve several fits at once.
 */
export function learningRateScheduler(fn) {
  return {
    [STATELESS_CALLBACK]: true,
    onEpochEnd(epoch, _logs, ctx) {
      ctx.optimizerOptions.learningRate = fn(epoch + 1, ctx.optimizerOptions.learningRate);
    },
  };
}

/** Keep the parameters of the best epoch by `monitor` (default `valLoss`, else `loss`). */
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
