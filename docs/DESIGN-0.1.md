# Design note: nn 0.1

*Neural networks as graphs on the grad tape: a functional layer API with
branches, dropout and concrete dropout, trained by the suite's optimizers,
exportable as one JSON file, and no hand-written backward pass.*

Status: implemented, all nine steps of section 8. grad 0.3, opt 0.2, proba
0.2 and mc 0.11 released; nn 0.1 written and tested (37 tests); ds 0.15
rebuilds `MLPRegressor` on it; the site has its page. Two deviations:
`concat` on matrices went into grad as 0.3.1 rather than waiting for 0.4,
since a branch cannot be joined without it; and `fitSync` was added beside
`fit`, because ds's estimator contract is synchronous and a `Pipeline` calls
`fit` and then `predict` without awaiting. This note began as a
design for a `ds.ml.nn` module; section 3 records why it became a package,
section 10 the review of the first draft and what it changed.

## 1. The gap

`ds.ml.mlp` is a feed-forward network with its own backpropagation: four
activations, each carrying a hand-written derivative, a chain of dense layers,
plain mini-batch SGD. `ds.ml.loss` keeps the same shape, one function per loss
and a derivative beside it, and `ds.ml.train` expects a model exposing
`forward` and `backward`. Everything in that stack is correct and everything in
it is closed: a new activation, a new loss, a skip connection or a dropout
layer each mean deriving and writing a backward pass by hand, which is the one
thing the suite already owns a package for.

Three things a user cannot do today, in the order they ask for them:

- **Branch.** Feed soil and leaf coordinates through their own layers and join
  them, or give the output two heads. The chain has one input and one output.
- **Regularize by dropout, and read uncertainty off it.** Monte Carlo dropout
  and its learned-rate form, concrete dropout, are the cheapest predictive
  intervals a network can give, and the only ones that scale past where the
  Gaussian process of ds 0.14 stops.
- **Write a loss.** A heteroscedastic head needs a Gaussian negative
  log-likelihood; a count target needs a Poisson one; a compositional target
  needs a loss in log-ratio space. Each is a derivative to write before it
  exists.

None of this is a limit of JavaScript. `@tangent.to/grad` already
differentiates any scalar built from its ops, replays a compiled graph at new
parameters, and serializes that graph as data; mc 0.10 is built on exactly
that.

## 2. What the user should write

A network for the guava yield residual: the two feature blocks on their own
branches, learned dropout, a head that predicts its own noise, and the things
a real dataset forces on the loop.

```js
import nn from "@tangent.to/nn";

const x    = nn.input(37);                              // 24 soil + 12 tissue + cycle
const soil = nn.dense(32, { activation: "relu" })(nn.slice(x, 0, 24));
const leaf = nn.dense(16, { activation: "relu" })(nn.slice(x, 24, 12));
const h    = nn.concreteDropout(nn.dense(32, { activation: "tanh" }))(
               nn.concat([soil, leaf, nn.slice(x, 36, 1)]));
const out  = nn.dense(2)(h);                              // [mean, log sd]

const model = nn.model(x, out, {
  loss: nn.losses.gaussianNLL, normalizeY: true, seed: 42,
});

await model.fit(X, y, {
  optimizer: "lbfgs",                 // 340 rows: full batch, exact gradient
  sampleWeight: w,                    // 0 where y is missing
  validationSplit: 0.1,
  callbacks: [nn.callbacks.earlyStopping({ patience: 20, restoreBest: true })],
  signal: controller.signal,          // a Stop button in the notebook
  onEpochEnd: (epoch, logs) => progress.textContent = `${epoch}: ${logs.valLoss.toFixed(3)}`,
});

model.predict(Xnew);                       // point prediction, dropout off
model.predict(Xnew, { samples: 200 });     // { mean, std, epistemic, aleatoric }
model.predictGradient(xnew);               // d mean / d x, as the GP gives it
model.clone().fit(Xboot, yboot);           // a fresh copy for a bootstrap refit
JSON.stringify(model);                     // architecture + weights, for an app
```

Three properties of that code are the design:

1. **The graph is data.** `x`, `soil`, `h` are symbolic tensors that remember
   which layer produced them from what. `nn.model` walks that record; nothing
   runs until `fit`.
2. **A layer is an object that owns its parameters.** `nn.dense(32)` returns a
   layer; calling it on a tensor records an application. Calling the same layer
   on two tensors shares its weights, which is how a siamese branch or a tied
   head is written.
3. **Training and inference are one graph in two modes.** Dropout is a mask
   multiplied in; at `predict` the mask is ones, at `predict({ samples })` it is
   drawn, and there is no second network to keep in step with the first.

## 3. Why a package, and what it borrows

### 3.1 Not a module of ds

ds is sklearn: an estimator, `fit(X, y)`, `predict(X)`, batch algorithms that
converge on their own. This is Keras: a graph one builds, a loop one drives by
epochs, callbacks, stochastic prediction. Users of one vocabulary do not look
for the other in the same place. The suite already prefers a package per
question (mc is not in proba, sem is not in ds, grad stands alone), ds is the
largest package of the suite by an order of magnitude (370 KB bundled against
42 for mc and 25 for grad), and this package will move at grad's pace with
breaking 0.x releases that ds users should not have to follow.

The dependency direction is then clean: `nn` depends on grad, opt and proba
and on nothing else. ds may depend on `nn` for one thing, a rebuilt
`MLPRegressor`, exactly as it depends on grad for the Gaussian process. A model
of `nn` sits in a ds `Pipeline` or `GridSearchCV` without any import, since
those check for `fit`, `predict` and `clone` and nothing more.

### 3.2 The reuse map

The rule for this package is that it composes. Every concern below has an owner
in the suite, and `nn` calls it rather than carrying a copy:

| Concern | Owner | What `nn` does |
|---|---|---|
| Differentiation, replay, graph serialization | grad | builds the objective in grad ops; `compile` with inputs (5.1) |
| Adam, RMSprop, momentum update rules | opt 0.2 | applies the exported step per parameter tensor inside its own batch loop (5.6) |
| L-BFGS, full batch | opt | `opt.lbfgs` on the flattened parameters with the tape's exact gradient (5.6) |
| Numerical gradient, for `checkGradients` | opt | `opt.numericalGradient` against `valueAndGrad` |
| Seeded random numbers: init, shuffles, masks, noise | proba | `createRng(seed)`, the same generator mc seeds with |
| Log-densities behind the losses | proba 0.2 | `distribution.logDensity(x, params)` on Vars, shared with mc (5.5) |
| Metrics (RMSE, MAE, R²) | ds, or the caller | not shipped; `fit` accepts metric functions and logs what they return |
| Preprocessing of X | ds `Pipeline` | nothing; `nn` scales only `y`, on request |
| Cross-validation, grouped folds, grid search | ds | nothing; `clone()` is what makes the model usable there |
| Worker execution | mc's `parallel.js` pattern, later | nothing in 0.1; the model is data so that this stays possible (5.9) |

What `nn` owns because nobody else does: symbolic tensors and layers, the
epoch loop with its callbacks and guards, the losses as expressions,
Monte Carlo prediction, and the JSON format of a model. That is the whole
package, and the reason it stays near 1 500 lines.

`ds.ml.train`'s callbacks (`earlyStopping`, `learningRateScheduler`,
`modelCheckpoint`) move here, since an epoch is a concept of this package and
of no other; ds keeps nothing of `mlp.js`, `train.js` or the derivative fields
of `loss.js`.

## 4. The constraints, and which ones bind

**C1. grad differentiates a function of its parameters; everything else is a
constant, and `compile` freezes constants into the plan.** A mini-batch, a
dropout mask and the uniform noise behind concrete dropout change on every
step. Today the only way to vary them through a compiled plan is to put them
in the parameter map, which computes a gradient with respect to the data and
the noise that nobody reads. *Binds.* 5.1 asks grad for inputs.

**C2. grad broadcasts scalars only.** `add(matmul(X, W), b)` with `X·W` of
shape `[n, d]` and `b` of shape `[d]` is a shape error. The header of `ops.js`
declines numpy broadcasting because a general `unbroadcast` doubles every
adjoint; the one case a network needs, a vector over the rows of a matrix,
folds back as a column sum and costs nothing. *Binds.* 5.1.

**C3. grad reduces whole tensors, not axes, and has no gather.** `sum` and
`mean` return one scalar; there is no way to pick rows by index. A softmax
over each row, a layer or batch normalization, an embedding, a convolution's
unfolding, a pooling window: each needs one of those. *Binds for
classification, normalization, sequences and convolutions, not for
regression.* 5.1 lists them as grad 0.4 and section 7 draws the 0.1 line
above them.

**C4. Rank two at most.** Matrices and vectors. A sequence `[n, T, F]` is
written `[n, T·F]` and sliced per time step; an image `[n, H, W, C]` is written
`[n, H·W·C]` and a gather knows where the neighbours are. Rank two is not what
keeps convolutions out; C3 is.

**C5. Cost is one tape node per op, on dense `Float64Array`s, on one
thread, without SIMD.** Around 300 Mflop/s in practice. A batch is a matrix, so
a step costs a handful of nodes regardless of batch size, and the compiled
replay keeps the buffers. Section 6 gives numbers; the short form is that
tabular, spectral and short-sequence data of agricultural size train in
seconds, and images do not.

**C6. The ops of grad are a closed set.** Since mc 0.10 the tape is the
serialization format, and `compileFromJSON` finds each node's op by name. An
adjoint can therefore live only in grad, and `nn` cannot add one. This is the
right property (a plan replays anywhere grad is loaded) and it sets a test for
what goes into grad: an op that serves only networks does not belong there.
Section 5.1 passes every requested op through that test.

**C7. `fit` runs on the thread that calls it.** In a notebook that is the
page. `fit` must yield, report and stop on request (5.6); moving it to a
worker is designed for, not built (5.9).

## 5. Design

### 5.1 What grad gains, in two releases

Each item below serves at least one other package of the suite, which is the
test C6 imposes.

**grad 0.3, needed by nn 0.1.**

- *Inputs.* `compile(f)` takes a function of the parameters alone; it gains a
  second argument at both ends:

  ```js
  const step = compile((p, feed) => loss(net(p, feed.X, feed.mask), feed.y, feed.w));
  step(params, { X: batch, mask, y: yBatch, w: wBatch });   // -> { value, gradient }
  ```

  `feed` is a map of tensors that are leaves of the tape but are not
  differentiated: the plan records them as `kind: 'input'` with a shape, and
  each replay copies the new data into the existing buffers. `valueAndGrad`
  gains the same second argument for the eager path. mc's subsampled
  likelihoods and ode's forcing terms are the other users.
- *Forward-only replay.* `step.value(params, feed)` runs the recompute pass
  without the backward sweep. `runPlan` today always runs both, which is right
  for an optimizer and twice the work for the validation loss at the end of
  every epoch and for the `k` passes of `predict({ samples: k })`.
- *A plan cache.* The plan signature covers parameter and input shapes, and
  `compile` keeps a small cache of plans keyed by signature rather than one
  plan, so a partial last batch, or a `predict` on a different `n`, builds
  its plan once and reuses it thereafter.
- *Row broadcasting.* `add`, `sub` and `mul` accept a `[n, d]` operand with a
  `[d]` operand, and only that pairing. The adjoint of the vector is the
  column sum of the incoming gradient. The spec of the op is unchanged, so the
  serialization format does not move.
- *Typed-array leaves.* Parameters and gradients cross the boundary as nested
  arrays today (`gradOf` returns `toNested`, `writeLeaf` reads nested), which
  allocates a tree of arrays per step. A leaf may arrive as `{ data:
  Float64Array, shape }` and its gradient comes back in that form, following
  the rule `gradOf` already states, a leaf keeps the form it arrived in. Then
  a training loop keeps every parameter and every Adam moment as one typed
  array and the step allocates nothing. `signatureOf` must learn that form,
  since today an object is taken for a parameter map.

**grad 0.4, needed by nn 0.2 (section 8).**

- *Reductions by axis.* `sum`, `mean` and `max` with `{ axis }`. mc needs a
  log-density per row of a matrix; sem, its covariances; nn, softmax, layer
  norm and batch norm.
- *Column broadcasting.* `[n, d] ⊕ [n, 1]`, the transpose of the row case with
  the same adjoint transposed. Needed to divide a row by its sum.
- *`gather(a, index)`* with a constant index matrix, adjoint scatter-add. One
  primitive covers an embedding (gather rows), a convolution's unfolding (a
  gather with the index matrix computed once from the kernel geometry), and
  max pooling (gather the windows, `max` by axis). `im2col` is therefore not
  an op. mc gains from it at once: `mul(v.tau, matmul(siteOneHot, v.z))` in
  the guava notebook becomes `mul(v.tau, gather(v.z, site))`, the `z[site]` of
  PyMC.

After 0.4 grad holds about thirty ops, which is what a minimal autograd has
always had, and everything in this package is composition.

### 5.2 Symbolic tensors and tracing

```js
class Tensor { constructor(shape, layer, inputs) }   // shape excludes the batch axis
```

`nn.input(d)` makes a root tensor. A layer's `apply(...tensors)` checks
shapes, records `{ layer, inputs }` and returns a new tensor. `nn.model(input,
output)` topologically sorts every tensor reachable from the output, checks
that the one root is `input`, and collects the distinct layers in that order.
That order is fixed at construction and is what `forward` walks.

`forward(paramVars, feedVars, ctx)` visits the sorted tensors, calls each
layer's `compute(params, inputVars, ctx)` with grad ops, and returns the
output Var. `ctx` is `{ training, masks }`: which mode, and the masks the loop
drew for this step.

Structural layers `nn.concat`, `nn.slice`, `nn.reshape` are layers without
parameters wrapping the grad op of the same name.

### 5.3 Layers of 0.1

- `dense(units, { activation, useBias, init })`. Activations `linear`,
  `relu`, `tanh`, `sigmoid`, `softplus` (as `log(1 + exp(x))`), `elu` and
  `gelu` as expressions until grad gives them kernels. `init` is `glorot`
  (default) or `he`, which is the default when the activation is `relu`.
- `lambda(fn, { outputShape, name })`. The escape hatch: `fn` receives the
  input Var and the grad ops and returns a Var. A custom activation, a fixed
  linear map such as an ilr basis, a mechanistic term. It has no parameters,
  and it serializes by name only: a model with a lambda layer reloads only
  where a function of that name is registered, which `fromJSON` says plainly
  in its error.
- `dropout(rate)` and `concreteDropout(denseLayer, options)`, section 5.4.
- `concat`, `slice`, `reshape`, and `add` for a residual connection.

`embedding`, `gru`, `conv1d`, `batchNorm` and `softmax` wait for grad 0.4
(section 8).

### 5.4 Dropout, and concrete dropout

`dropout(p)` in training mode multiplies its input by a mask drawn by the
loop, `Bernoulli(1 − p) / (1 − p)`, so activations keep their expectation. At
`predict` it is the identity. At `predict({ samples: k })` the loop draws `k`
masks per layer and runs `k` forward passes.

`concreteDropout(denseLayer, options)` learns its rate (Gal, Hron and Kendall,
2017). It wraps the dense layer it feeds, as the reference implementation
does, because its weight regularizer is written on that layer's `W`; a
free-standing rate layer feeding a `concat` or two layers would have no single
`W` to regularize. The wrapper owns one parameter, `logitP`, with `p =
sigmoid(logitP)`, and its mask is the relaxed Bernoulli

```
z = sigmoid((logit p + logit u) / t),    u ~ Uniform(0, 1) per element,
```

with temperature `t = 0.1` by default. The uniform draws are an input like any
mask; the mask itself is an expression in `p`, so the gradient reaches the
rate. The wrapper contributes two terms to the objective, added by `nn.model`:

```
weightReg · ||W||² / (1 − p)                       W of the wrapped dense layer
dropReg  · K · (p log p + (1 − p) log(1 − p))      K = width of the dropped tensor
```

where, following the reference implementation, `weightReg = l² / (τ N)` and
`dropReg = 2 / (τ N)` with `N` the number of training rows, `l` the prior
length scale (`priorLengthScale`, default `1e-2`, in units of the
standardized inputs) and `τ` the model precision, which is 1 when the head
learns its own noise. The two coefficients are computed at `fit` from `N` and
handed to the graph as scalar inputs in the feed rather than baked as
constants: a model refit on a bootstrap subset, which is how the guava
notebook tests a recommendation, has a different `N` and must not be replaying
the coefficients of the first fit.

`{ perFeature: true }` on a concrete dropout wrapping the first layer learns
one rate per input column instead of one per layer. A column the network can
drop without cost gets a rate near one; a column it needs, near zero. That is
a relevance per variable, the analogue of the ARD length scales of the ds
Gaussian process, for the price of `d` extra parameters.

`predict({ samples })` on a network with dropout returns

```
mean       = average of the k predicted means
epistemic  = standard deviation of the k predicted means
aleatoric  = root mean of the k predicted variances (NLL head only, else 0)
std        = sqrt(epistemic² + aleatoric²)
```

MC dropout's intervals are not calibrated out of the box. The remedy is the
one the guava notebook applies to the GP: scale `std` by a conformal factor
fitted on held-out residuals. `nn` does not do that itself; it reports the
two components so the caller can.

### 5.5 Losses: negative log-likelihoods with weights

A loss is a function `(yPred, yTrue, w) → Var` written in grad ops, where `w`
is a per-row weight that defaults to ones and is applied before the mean.
That one argument covers three needs at once: a missing target (`w = 0` on
that row, the row still trains every other head), class or site imbalance,
and importance weights.

Every loss worth shipping is a negative log-density, and the suite already
evaluates those on Vars: mc 0.10 gave seven of its distributions a
`logDensity(value)` written in grad ops, each a five-line wrapper over the
parameters of the matching proba distribution. Rather than write the same
seven lines a third time here, the Var-aware evaluation moves down to where
the distributions live.

**proba 0.2.** Every distribution in the registry gains

```js
normal.logDensity(x, { mu, sigma })   // -> Var, elementwise, shape of x
```

accepting numbers, arrays or Vars for `x` and for each parameter, and
returning the log-density of each element without reducing it. `logpdf`
stays as the fast scalar path for plain numbers. The thirteen densities are
written once in grad ops (`lgamma` is there for gamma, beta, Student-t,
Poisson and binomial), and two tests pin them: on plain numbers `logDensity`
agrees with the scipy-validated `logpdf`, and its gradient in `x` through
grad agrees with the analytic `dlogpdf`. proba therefore depends on grad,
which depends on lina; the three are the suite's infrastructure and all
MIT. The densities sit in one module, `src/density.js`, so a bundler keeps
them out of a build that only calls `quantile`; a CDN user loads grad
alongside proba, 25 KB, which is the cost of the decision and is accepted.

**mc 0.11** deletes its seven `logDensity` bodies and delegates:
`Distribution.logDensity(value)` becomes `sum(this._dist.logDensity(value,
this._params()))`. A new mc distribution is then a constructor and a
`_params()`, and the three its README had planned (Exponential, StudentT,
Poisson) arrive in the same release, so a Poisson or a Student-t observation
model is writable in mc the day proba ships. Priors keep their analytic
gradients through `dlogpdf`, the deviation DESIGN-0.10 records, since that
path is faster and nothing here changes it.

**nn's losses** are then one line each over the elementwise density:

```js
gaussianNLL = (yPred, yTrue, w) =>
  neg(weightedMean(normal.logDensity(yTrue, { mu: col(yPred, 0), sigma: exp(col(yPred, 1)) }), w));
```

`nn.losses` ships `mse`, `mae` (as `mean(w · maximum(r, −r))`, grad having no
`abs`), `huber`, and the likelihood losses `gaussianNLL` on a `[mean, log sd]`
output, `studentTNLL` on the same output plus a fixed or learned `nu` for
robust regression, `poissonNLL` on a log-rate output for counts (fruits,
seeds, plants), and `binaryCrossEntropy` from `bernoulli.logDensity` on the
logit. A user's loss is any function of the same signature, and any proba
density is one `neg(weightedMean(...))` away from being one.

Multiclass cross-entropy needs a row softmax and waits for grad 0.4.

### 5.6 `fit`

```js
await model.fit(X, y, {
  optimizer: "adam" | "lbfgs" | "rmsprop" | "momentum",
  learningRate: 1e-3, epochs: 100, batchSize: 32,
  sampleWeight, validationSplit: 0, validationData: [Xv, yv],
  shuffle: true, clipNorm, metrics: { rmse }, callbacks: [], onEpochEnd, signal, verbose,
});
```

- **It is asynchronous.** `fit` returns a promise and yields to the event loop
  at the end of every epoch, so a notebook page repaints, `onEpochEnd` can
  update a progress line, and an `AbortSignal` stops the loop between two
  epochs with the model in a consistent state. This is what makes a worker a
  convenience rather than a requirement.
- **`normalizeY`** is a model option, as on ds's Gaussian process: `fit`
  standardizes `y` and `predict` undoes it, including on the `log sd` column
  of an NLL head. `fit` touches `X` not at all; the ds `Pipeline` owns that.
- **The objective** is built once,

  ```js
  (p, feed) => add(loss(forward(p, feed, { training: true }), feed.y, feed.w), regularizers(p, feed))
  ```

  and compiled with inputs.
- **Mini-batch optimizers** come from opt 0.2, which exports its update rules
  (`adamStep`, `rmspropStep`, `momentumStep`, each `(state, grad, options) →
  state`) alongside the full-batch drivers it has. `fit` owns the loop:
  shuffle, slice a batch, draw the masks, call the compiled step, clip the
  gradient norm if `clipNorm` is set, apply the update per parameter tensor.
  The learning rate is read from one options object at every step, which is
  what keeps `learningRateScheduler` working.
- **`optimizer: "lbfgs"`** is full batch: the parameters are flattened into
  one vector, the objective is the compiled step over all rows with masks
  redrawn per evaluation only when the model has no dropout (with dropout the
  objective is stochastic and L-BFGS is refused with a message that says why),
  and `opt.lbfgs` runs with `maxIter = epochs`. On a few hundred rows this
  converges in tens of evaluations where Adam needs hundreds of epochs, and it
  is the case the suite meets most often.
- **Guards.** A non-finite loss stops `fit` with an error naming the epoch
  and the likely causes (learning rate, unscaled `y`, an exploding
  recurrence). `earlyStopping({ patience, minDelta, restoreBest })` restores
  the best weights when it stops, and `restoreBest` defaults to true.
- **`metrics`** is a map of functions `(yTrue, yPred) → number` evaluated on
  the validation rows in inference mode each epoch; `logs` carries `loss`,
  `valLoss` and one key per metric. `nn` ships none, and ds's `ml.metrics` fit
  the signature.

### 5.7 `predict`, and around it

`predict(X)` runs the forward replay (`step.value`, 5.1) in inference mode, on
a plan keyed by the shape of `X`, and undoes `normalizeY`. `predict(X, {
samples, seed })` runs it `k` times with drawn masks; the seed makes an app
show the same interval twice. `predictGradient(x)` closes the parameters over
as constants and takes grad's `jacobian` of the mean column with respect to
the input row, on the eager path, which is one row and does not need a plan.

`nn.ensemble(makeModel, { members: 5, seeds })` fits `m` clones with different
seeds and predicts their mean and spread. Deep ensembles are better calibrated
than MC dropout (Lakshminarayanan, Pritzel and Blundell, 2017), and the helper
is a loop of ten lines; it exists so that the better default is one call away.

`nn.checkGradients(model, X, y)` compares the compiled gradient against
`opt.numericalGradient` on a handful of parameters and reports the largest
relative error. It is for whoever writes a loss or a lambda layer.

### 5.8 The estimator contract

`nn.model` returns an object with `fit`, `predict`, `clone`, `getParams`,
`setParams`, `summary`, `toJSON` and the static `nn.fromJSON`. `clone()`
re-traces the graph with fresh parameters from a new seed, which is what a
cross-validation fold or a bootstrap replicate needs, and a second `fit` on
the same model continues from its current weights (`warmStart` is the
default, since the alternative is `clone().fit`). `summary()` prints the
layers, their output shapes and the parameter count.

### 5.9 The model is data, and that is the app story

`toJSON` writes the architecture as a list of layer configs and their wiring,
`{ type, name, config, inputs }`, the parameter map, the `normalizeY`
statistics, and a format version; `fromJSON` rebuilds the layers from their
configs. A network of 2 500 parameters is 30 KB of JSON; a 64-unit GRU on ten
variables, 150 KB. An app loads grad and `nn` from a CDN (about 45 KB
together), calls `nn.fromJSON`, and has `predict`, `predict({ samples })` and
`predictGradient` with nothing to refit, unlike the Gaussian process whose
bundle carries its training matrix and rebuilds a Cholesky on load.

The same property is what a worker needs later: the architecture, the
parameters, the seed and the batch schedule are all data, and a worker
rebuilds the compiled step from them the way mc rebuilds a model from
`Model.toJSON`. The lambda layer is the one exception and 5.3 names it.

The format is this package's own, as mc's is. A dense network is a few lines
to rewrite in any other framework from the parameter map; there is no ONNX or
TensorFlow.js bridge, and none is planned.

## 6. Breaking points

- **Scale.** A dense layer costs one `n × d_in × d_out` matmul per step.
  Tabular data of 340 rows: an epoch in under a millisecond, three hundred
  epochs, two hundred Monte Carlo passes and two hundred bootstrap refits all
  in seconds. A GRU over `T = 100`, ten inputs, 64 units, batches of 32: about
  50 Mflop per step, 0.1 to 0.2 s, an epoch of a thousand sequences in five
  seconds. A Conv1D over spectra of a thousand channels: seconds per epoch.
  Conv2D on a few thousand small images: minutes per epoch, a prototype and
  not a training run. Workers parallelize folds and ensemble members, not a
  matmul; images at scale are a GPU's job and no package of the suite's.
- **The concrete dropout hyperparameters.** `priorLengthScale` sets how much
  the rate is pushed up, and the result is sensitive to it on small data; the
  default is the reference implementation's, not a universal one. The API
  docs say so.
- **Uncalibrated intervals.** MC dropout under-covers on held-out data as
  reliably as a marginal-likelihood GP does. Reporting `epistemic` and
  `aleatoric` separately is what makes the conformal fix possible; it is not
  the fix. `nn.ensemble` is the better default when five fits are affordable.
- **Plan churn.** Each new input shape compiles a plan. A loop with a fixed
  batch size and one partial batch makes two; a `predict` on a new `n` makes
  a third. The plan cache is bounded and keyed by shape, so this is a warm-up
  cost, not a leak.
- **Lambda layers do not travel.** A model with one reloads only where the
  function is registered under its name.

## 7. Out of scope for 0.1

Everything that needs grad 0.4 (`embedding`, `gru`, `conv1d`, `batchNorm`,
`layerNorm`, `softmax` and multiclass cross-entropy, attention), which is nn
0.2; convolutions in two dimensions, expressible after 0.4 but not on the
roadmap until a use case asks; GPU or WebGPU execution; training on a worker
(C7, designed for, not built); monotonicity constraints; ONNX; resuming a
`fit` with its optimizer state.

## 8. Order of work

1. grad 0.3: inputs in `compile` and `valueAndGrad`, `step.value`, the plan
   cache, row broadcasting in `add`, `sub`, `mul`, typed-array leaves. Tests
   against finite differences.
2. opt 0.2: `adamStep`, `rmspropStep`, `momentumStep`, factored out of the
   drivers that already contain them.
3. proba 0.2: `logDensity` on all thirteen distributions in `src/density.js`,
   proba depending on grad; the two consistency tests against `logpdf` and
   `dlogpdf`. mc 0.11 delegates its seven and adds Exponential, StudentT and
   Poisson.
4. nn 0.1 core: `Tensor`, `Layer`, `input`, `dense`, activations, `lambda`,
   `concat`, `slice`, `add`, `model` with `forward`, `fit` with the opt steps
   and with L-BFGS, `normalizeY`, sample weights, the guards, `predict`,
   `clone`, `summary`. Tests: recover a linear map exactly; `checkGradients`
   on every loss; match `ds.ml.mlp` on its own test set before it is deleted.
5. `dropout`, `predict({ samples })`, `ensemble`; then `concreteDropout`
   with its regularizers and `perFeature`. Tests: the learned rate decreases
   as `N` grows on the same generating process, which is the paper's headline
   result; the gradient in `logitP` matches finite differences; `perFeature`
   gives a rate near one to a pure-noise column.
6. `nn.losses` over proba's densities, `predictGradient`, `callbacks`
   moved from ds with `restoreBest`.
7. `toJSON` / `fromJSON`; first release.
8. ds 0.15: `MLPRegressor` rebuilt on `nn` (`layerSizes`, `activation`,
   `learningRate`, `epochs`, `batchSize`, `verbose` unchanged; `dropout` and
   `seed` added); `mlp.js`, `train.js` and the derivative fields of `loss.js`
   removed; `createRandomGenerator` of `RandomForest.js` replaced by proba's
   `createRng` while there.
9. Site: a package page `suite/src/content/docs/nn.md`; the ds page loses its
   MLP section and points here.
10. grad 0.4 and nn 0.2: axis reductions, column broadcast, `gather`; then
   `embedding`, `gru`, `conv1d`, `batchNorm`, `softmax`. mc's `matmul(oneHot,
   z)` becomes `gather(z, index)` in the same release.

## 9. After 0.1

Weighted multi-head losses (`{ yield: 1, tss: 0.5 }` over several output
tensors, which also needs `nn.model` to accept several outputs); resuming a
`fit` with its optimizer state; per-epoch checkpoints to the notebook's
storage; the worker.

## 10. Review

The first draft, written as a ds module, was checked claim by claim against
grad 0.2.0, opt 0.1.2, proba 0.1 and ds 0.14.0, then revised through the
questions that turned it into a package. What was found, and what happened:

**Changed the design.**

- *It was in the wrong package.* The draft added `ds.ml.nn`. The idiom, the
  size, the release cadence and the dependency direction all said otherwise;
  section 3.1 is the argument, and the reuse map in 3.2 is what the move
  forced into the open: without it, `nn` would have carried its own Adam, its
  own RNG and its own callbacks.
- *grad had no test for what belongs in it.* Once the adjoints had to live in
  grad (C6), the draft's list of primitives risked turning a tape into a
  tensor library. The test adopted, an op must serve two packages, reshaped
  the list: `im2col` is not an op, it is a `gather` with a precomputed index,
  and `gather` is what gives mc the `z[site]` indexing it lacks.
- *`predict({ samples })` would pay for a backward sweep it never reads.*
  `runPlan` always differentiates. Two hundred Monte Carlo passes on a
  compiled plan would cost about twice what they should, and the eager
  alternative rebuilds the tape every pass. 5.1 asks grad for a forward-only
  replay, and 5.7 routes `predict` and the validation loss through it.
- *Concrete dropout had no defined `W` to regularize.* The draft made it a
  free-standing layer whose regularizer referred to "the dense layer it
  feeds", undefined when it feeds a `concat` or two layers. It is now a
  wrapper around one dense layer, as in the reference implementation.
- *The regularizer coefficients depend on `N` and would be frozen into the
  plan.* A model refit on a bootstrap subset has a different `N`; baked as
  constants, the second fit would silently use the first fit's coefficients.
  They travel in the feed (5.4).
- *The loop had no way to say where a target is missing.* Multi-trait targets
  with gaps are the rule in field data; a loss without weights drops the row.
  Sample weights are now part of the loss signature (5.5).
- *`fit` standardized nothing, including `y`.* A Gaussian NLL head on raw
  Mg/ha diverges at initialization. `normalizeY`, named as on the GP (5.6).
- *Nothing let a ds tool refit the model.* Cross-validation, grid search and
  the bootstrap all need a fresh copy; `clone()` (5.8).
- *No escape hatch.* Every need outside the catalogue was a pull request;
  `lambda` (5.3), with its serialization limit stated.
- *`fit` would freeze the page.* Asynchronous, yielding per epoch, with an
  `AbortSignal` (5.6).
- *Adam by mini-batch was the only optimizer.* On the few hundred rows the
  suite usually sees, full-batch L-BFGS with the exact gradient is the right
  tool and opt already has it (5.6).
- *No gradient clipping, no non-finite guard, early stopping that did not
  restore the best weights.* All three in 5.6.
- *A tree of nested arrays per step.* The draft did not notice that grad
  converts every parameter and every gradient to nested arrays at the
  boundary. 5.1 asks for typed-array leaves.
- *The façade named options `MLPRegressor` does not have.* The estimator's
  option is `layerSizes`, not `hiddenLayers`; section 8 lists the real ones.
- *The concrete dropout test was wrong.* The draft claimed the learned rate
  "falls toward zero on noiseless data". The paper establishes that it falls
  as `N` grows; section 8 tests that.
- *The losses were a third copy of the log-densities.* The draft wrote them
  as expressions and left the sharing question open. Decided: the Var-aware
  evaluation moves down to proba, mc delegates, and nn's losses become one
  line each (5.5). proba takes on a dependency on grad for it, which its
  users on a CDN pay in 25 KB; mc gains the three distributions its README
  had planned (the draft said six, counting proba's registry rather than
  mc's classes).

**Checked and kept.**

- The row-broadcast adjoint is a column sum, and the `ops.js` header's
  objection to numpy broadcasting does not apply to the `[n, d] ⊕ [d]` case.
- opt's `adam` is a full-batch driver around `descend` with `maxIter` and
  `tol` and no hook for a loop that owns the sampling; exporting the update
  rule is the right cut.
- `ds.ml.train`'s callbacks see `(epoch, logs)` only, and the scheduler writes
  `optimizer.learningRate`; both survive as long as `fit` reads its rate from
  a shared options object.
- proba's `createRng` (xoshiro128\*\*, seeded through splitmix32) is what mc
  seeds with; `nn` uses it for initialization, shuffles, masks and the
  concrete dropout noise, so a seed reproduces a fit end to end.
- Softmax stays blocked without axis reductions: a row sum can be faked with
  `matmul(exp(z), ones)`, but dividing `[n, d]` by the resulting `[n, 1]` needs
  a column broadcast, and a stable softmax needs a row max besides.
- grad's `unaryFn` escape hatch is private, so `nn` cannot add `abs` or
  `softplus` as kernels; `maximum(r, neg(r))` and `log(add(1, exp(x)))` are
  expressions that do the same, at a few nodes' cost.
- `jacobian` handles a scalar or vector output, so `predictGradient` slices
  the mean column first.
- The bundle estimate. grad is 25 KB for 2 000 lines and mc 42 KB for 4 600;
  what `nn` owns (5.2 to 5.9) is about 1 500 lines, and it stays there because
  every primitive is in grad and every optimizer in opt.

## 11. Open questions

- Whether `nn.model` should accept several inputs, `nn.model([xSoil, xLeaf],
  out)`, with `fit([Xs, Xl], y)`. The graph supports it; the estimator
  contract (`fit(X, y)`) does not. Proposal: one input in 0.1, slice inside
  the graph; several outputs first (section 9), since multi-head losses ask
  for them.
- Whether `gaussianNLL` parameterizes the scale as `log sd` or `softplus`.
  `log sd` matches mc and the notebook; `softplus` is gentler at
  initialization. Proposal: `log sd`, with the second column's bias
  initialized to 0, which is `log 1`.
- Whether an unseeded model draws from `Date.now()` as proba does by default.
  Proposal: yes, and `summary()` prints the seed it drew so a run can be
  repeated.
