# Design note: nn 0.2, sequences

*Recurrent layers over sequences of any length, on grad 0.4's tensors of any
rank, with padding that changes nothing.*

Status: GRU and LSTM implemented and checked against PyTorch and base R.
Targets per step, bidirectional and stateful layers are open (section 6).
This note settles the questions Phase 0 of
[issue #1](https://github.com/tangent-to/nn/issues/1) listed. The note
records the decisions as they were taken, which differ from the issue in
three places: the input is `input([T, F])`, not `sequence(T, F)`; the mask
comes from the rows, not from a `fit` option; and grad went to any rank, not
rank three.

## 1. A sequence is a row

`nn.input([T, F])` declares a row to be `T` steps of `F` features; `T` is
`null` for any length. `Tensor.shape` stays the shape of one row, batch axis
excluded, so a vector row is `[d]` as before and nothing that reads `[d]`
changes. `input(d)` keeps its meaning.

A row arrives as an array of steps, each an array of `F` numbers, or one
number when `F` is 1. This is the shape the data has in an application: an
array of records per subject, per site, per trip. A flat `T·F` row is not
accepted for a sequence input. It would be ambiguous for an open `T`.

## 2. Padding and the mask come from the rows

`model.inputFeed(X)` pads a batch at the end, to `T` when it is fixed and to
the longest sequence otherwise, and adds `mask`, `[n, T]`, 1 for a real step,
when some sequence is shorter. With no padding there is no mask, and the
compiled plan has no mask nodes. grad keys plans by input names and shapes,
so the two plans coexist.

The mask is an input of the graph, a feed key like the dropout masks. It is
not a property of the symbolic tensor. `predict` builds it from the rows,
as `fit` does, so a caller never passes one. Serialization does not change.
Every recurrent layer in the model reads the same mask. Stacked layers share
`T`, so it applies to all of them.

A recurrent layer steps with `h = m · h_new + (1 − m) · h_old` (and `c` for
the LSTM). A padded step carries the state and receives no gradient through
`h_new`. A real step is exactly `h_new`: `1 · x + 0 · y` rounds to `x`. So a
sequence's outputs are bit for bit the same alone and inside a padded batch,
which the tests check.

Padding is at the end only, so the last real step's state is the state at
`T`. Left padding would need a gather of each row's last real step. It buys
nothing for a layer that carries its state through the padding.

## 3. Shapes through the layers

- `gru(H)` and `lstm(H)` take `[T, F]` and return `[H]`, the last state. With
  `returnSequences`, they return `[T, H]`, every step, a padded step
  repeating the last real one. That is the input a stacked recurrent layer
  needs.
- `dense`, `slice`, `concat`, `add` and `dropout` work on the last axis, so
  on a sequence they act at every step. grad 0.4's batched `matmul`
  (`[n, T, F] · [F, H]`) makes `dense` one product.
- A dropout mask on a sequence is drawn per element at the batch's `T`; the
  `null` in its declared shape is filled in when it is drawn.
- The model's output must be one vector per row. Targets per step need a loss
  that reads the mask, and that is section 6.

`summary` prints an open length as `T`.

## 4. The cells

PyTorch's equations and gate order (GRU `r, z, n`, LSTM `i, f, g, o`). The
fixtures then come from `torch.nn.GRU` and `torch.nn.LSTM` without any
translation but transposes. Parameters per layer, `F` inputs, `H` units,
`G` gates: `W` `[F, G·H]`, `U` `[H, G·H]`. The GRU has the two biases
`bW` and `bU`, because its reset gate multiplies `h U_n + bU_n`, so the two
are not interchangeable (Keras's `reset_after`). The LSTM has one `b`, since
its two biases only appear summed.

The input projection of all steps is one batched product before the loop.
The loop does the recurrent product and the gates, about twenty nodes a
step. The first step skips the products with the zero state.

Initialization follows Keras: Glorot-uniform `W`, an orthogonal `H × H`
block per gate in `U`, zero biases but the LSTM's forget gate, which starts
at 1.

## 5. Format

`nn/2` is written only when the graph has a shape of rank above one or a
recurrent layer, which nn 0.1 could not rebuild. Every other model is still
written as `nn/1`, so a dense model saved by nn 0.2 loads in nn 0.1. Both
formats are read, and a newer one is refused by name. The `nn/1` fixtures in
`tests/fixtures/nn1-models.json` were written by nn 0.1.2. They must reload
with the same predictions and summary.

## 6. Open

- **Stateful layers and an initial state.**
- **Memory.** A compiled plan keeps a value per node for the rows it was
  given, and a recurrent layer unrolls to about twenty nodes a step (grad
  0.4.1 shares the gradient and backward buffers, which halved a training
  plan). `predict` therefore works in chunks of 128 rows, or fewer so that a
  chunk holds at most 4096 steps. Validation in `fit` and `evaluate` still
  runs whole: chunking them is exact for the built-in losses, which are
  weighted means, but not for any custom loss.

## 6b. Done since: targets per step, bidirectional layers

- A model's output may keep the input's time axis. `targetFeed` then pads
  the targets like the inputs. Every step becomes a target row, and a padded
  step becomes a missing target with weight zero. So the row-level checks,
  the one-hot labels and every loss's weighted mean apply unchanged.
  `normalizeY` is computed from those weighted target rows. That is the same
  sum, in the same order, as the per-row statistics it replaces.
- `bidirectional` reverses each row within its own length with a `gather`,
  using a per-row index of steps the batch carries (`nn/reverse`). The index
  is row-local (`L − 1 − t`, padding in place), and the batch offsets are
  added in the graph, so chunked `predict` and mini-batches slice it like any
  input. The reversal is its own inverse, which puts the backward outputs
  back in time order.

## 6c. Attention

- `multiHeadAttention` is self-attention only (query, key and value are the
  same sequence), with output width equal to input width, as PyTorch's
  module with one `embed_dim`. Padded keys get a score of −1e9. After the
  softmax's shift by the row maximum, `exp` of that is exactly 0, so a real
  step's output is bit for bit what it is alone. Queries at padded steps
  compute finite values that nothing downstream reads: pooling and the loss
  weights leave them out.
- `transformerEncoder` is one block, with the attention, the feed-forward
  network and the two norms as its parameters (`attention/*`, `ff1/*`,
  `ff2/*`, `norm1/*`, `norm2/*`), so a stack is a list of blocks. Dropout is
  drawn by the training loop at PyTorch's three places, like any other
  dropout mask.
- No causal mask and no cross-attention yet: an encoder, not a decoder.

## 6d. Fitting in parallel

- `fitMany` is the one parallel primitive: independent fits, each model in
  place. `ensemble` uses it; ds's cross-validation can.
- A job crosses as the model's JSON, its generator's state, the data and
  the fit options; it comes back as the parameters, the target scaling, the
  generator's state and the history. `fromJSON` rebuilds the same model, so
  the worker runs the same code on the same numbers: the result is bit for
  bit the calling thread's, which the tests check in every runtime.
- In a browser a worker first starts from nn's `worker.js`, written as
  `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`
  in nn's own code: Vite and webpack (and, by its documentation, Parcel) recognize that form and build
  the worker with nn in it, so a bundled application needs nothing. Where
  it cannot start (nn served from another origin, as from a CDN, which a
  worker may not be), the worker is a `blob:` module importing
  `import.meta.url`, which keeps the caller's origin and may import from
  anywhere. Deno takes the `blob:` module directly; Node a `worker_threads`
  eval worker doing the same import. `dist/index.js` ships unminified: the
  minifier dropped the comments (`webpackIgnore`, `@vite-ignore`) that keep
  a bundler from rewriting the `import(url)` loading setup modules.
- `createWorker` hands the start to the application: its own module,
  which imports nn and its custom code and calls `serveWorker()`, written
  in the same recognized form so that its bundler builds everything into
  it. `workerModule` names a module to import instead of nn's URL.
  fitMany's workers carry a flag, so an application that runs again inside
  one cannot start workers from there.
- A worker says it is ready, is sent the setup modules, says they loaded,
  and then takes jobs: one handshake whichever way it started.
- Functions do not cross; the worker asks for them. `fit` is a generator,
  and every call of a callback, `onEpochEnd`, a metric or `onCheckpoint`
  goes through one helper. In the calling thread it calls the function. In
  a worker the function is a stand-in, and the helper yields a request
  instead, carrying the weights and the optimizer's options; `fit` sends it
  to the calling thread, which runs the function on its copy of the model
  and answers with a stop, the options and the weights, and the generator
  resumes with them. The worker waits at every such call, so the order of
  events is the one-thread order and a stop lands on the same epoch.
- `earlyStopping` and `modelCheckpoint` carry their type and configuration
  and are rebuilt in the worker rather than asked; their state comes back
  at the end. A signal's abort is posted to the worker, which aborts its own.
- Code the fit itself runs (a custom layer, a lambda, a custom loss) is
  registered under a name and loaded in every worker by a `setup` module.
  A setup module whose default export is a function is called with the
  worker's `{ nn, grad }`: the registrations land in the worker's own
  registry and the code uses the worker's own grad, with no URL to match
  (nn on jsDelivr imports grad by a URL of jsDelivr's choosing, and a second
  copy of grad is refused). `nn.grad` is that same grad in the calling
  thread. A lambda saves the name it was registered under rather than its
  function's `name`, which a minifier changes. A custom loss saves its name since
  `registerLoss`; huber's delta and studentTNLL's nu are saved too, which
  they were not before, and a worker would have trained the defaults.
- What jobs share runs in order. Jobs sharing a model, a callback object,
  an `onEpochEnd` or an `onCheckpoint` function form a chain, fitted in
  one worker in the jobs' order, each job sent only when the one before it
  is done, so it starts from the state that one left: the shared thing
  sees the one-thread sequence. Metrics are pure by contract and
  `learningRateScheduler` is marked stateless, so sharing them chains
  nothing. Two closures over one variable cannot be seen; that is
  documented. `ensemble` gives each member its own `earlyStopping` and
  `modelCheckpoint`, made like the one given; before, the members shared
  one, so a member could start with the last one's best loss and have its
  weights restored to them.
- Not here: one fit split across workers (data-parallel gradients). The
  per-worker gradients would be summed in another order, deterministic for
  a given number of workers but not the one-thread result.

## 7. Authoring and saving

- `sequential` writes the chaining and returns the functional model, so a
  stack has one implementation, one summary and one saved form.
- Shape errors are raised where the layer is applied and carry its label:
  `gru "encoder": ...`, or `sequential: layer 2, gru: ...`. The first
  forward pass also checks every layer's result against its declared shape.
  That check is what catches a lambda or a custom layer whose `compute` and
  `outputShape` disagree, before the mismatch surfaces further down.
- Custom layers reload through `registerLayer(type, fromConfig)`. The model
  restores the parameters afterwards, so `fromConfig` only rebuilds the
  configuration.
- Training checkpoints. DESIGN-0.1 section 7 left them out. They are in,
  with a test that makes them a guarantee rather than a convenience: a run
  interrupted and resumed through JSON must end bit for bit where the
  uninterrupted run ends. Exactness needs everything a later epoch reads:
  - the parameters and target scaling;
  - the optimizer's moments;
  - the random generator's position (proba 0.2.4's `getState`);
  - the split;
  - the shuffle order, which each epoch shuffles further rather than drawing
    afresh;
  - the learning rate a schedule left;
  - the history;
  - the callbacks' state.

  L-BFGS restarts its memory every chunk of ten iterations, so a chunk
  boundary is a clean resume point.

  A fingerprint of the data, together with the optimizer, the batch size
  and the shuffle setting, refuses a resume that could not be exact. An
  abort is not saved as a stop; an early stop is.

## 8. Validation

- `tests/references/rnn_reference.py`: ten stacks (GRU, LSTM, two stacked
  layers of each, GRU into LSTM, a dense head, equal and ragged lengths, up to
  twelve steps). Each sequence runs alone through PyTorch in float64, giving
  the outputs and the gradient of `sum(weight · output)` for every parameter.
- `tests/references/rnn_reference.R`: the same outputs from the equations
  written in base R. PyTorch and R agree to 5e-16.
- `tests/recurrent.test.js`: the stacks as one padded batch in nn, to 1e-12.
  Alone against batched: outputs bit for bit, and the batch's gradient is the
  sum of each sequence's alone. Save and reload. Training a GRU to sum a
  sequence of any length. `checkGradients` on a masked, stacked model.
  Five deliberate mutations of the cell (swapped gates, no mask, Keras's
  reset-before variant, a differently rounded masked update) each fail
  between 6 and 19 tests.
- Speed, one core: GRU of 64 units over 100 steps of 10 features, batch 32,
  about 8 s per thousand sequences per epoch (LSTM 11 s). Predicting a
  thousand sequences takes about 5 s.
