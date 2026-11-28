# Benchmarks

The standing benchmark suite: the models nn is used for, at sizes that run
in seconds, each in a Node process of its own.

```sh
npm run bench                       # every workload, compared with baseline.json
npm run bench -- gru transformer    # some of them
npm run bench -- --repeat 3         # timings the median of three runs
npm run bench -- --local            # grad, opt, proba from ../grad/src, … (unreleased changes)
npm run bench -- --save             # write the results as the new baseline
npm run bench:profile -- gru --local   # where the time goes, by package and function
```

Each workload reports:

- training time per epoch per 1000 rows or sequences, after the first epoch
  (for L-BFGS, per ten iterations over the 340 rows);
- the time spent compiling plans, for training and for prediction;
- prediction throughput, and the latency of one row once V8 has optimized it;
- the peak resident memory of the process;
- a **fingerprint**: the last training loss and a weighted sum of the
  predictions.

The same code gives the same fingerprint on every run (the suite refuses a
workload whose two runs differ). A change that alters it has changed the
arithmetic: the table says `drift`, and above 1e-6 the run fails. Timings
depend on the machine, which the baseline records. The reference tests
(`npm test`, against PyTorch and R) are what say the numbers are right. The
fingerprint only says they did not move.

| workload | model | data |
|---|---|---|
| `tabular-regression` | ds's MLPRegressor defaults: dense 16 relu, adam, batch 32 | 2000 × 8 |
| `tabular-deep` | two dense 64 relu with dropout 0.1, batch 64 | 2000 × 20 |
| `tabular-lbfgs` | dense 16 tanh, full-batch L-BFGS | 340 × 8 |
| `classification` | dense 32 relu, 3 classes, cross-entropy | 2000 × 10 |
| `gru` | GRU 64, dense head | 256 sequences, 100 steps × 10 |
| `gru-ragged` | the same, lengths 50 to 100 (padding and mask) | 256 sequences |
| `lstm` | LSTM 64, dense head | 256 sequences, 100 steps × 10 |
| `bigru-per-step` | bidirectional GRU 32, a target at every step | 256 sequences, 20 to 50 steps × 6 |
| `transformer` | positional encoding, encoder (2 heads, ff 32), mean pool | 256 sequences, 50 steps × 16 |

## Results, November 2026

Intel Core i7-8557U (4 cores, a laptop), Node 26, one thread. Median of three
runs. `baseline.json` holds them with grad 0.4.0 as installed.

| workload | train ms/1000 | predict ms/1000 | latency | peak MB | grad 0.4.1 (blocked kernels): train, predict |
|---|---|---|---|---|---|
| tabular-regression | 2.4 | 1.5 | 4 µs | 58 | within noise |
| tabular-deep | 21.5 | 8.3 | 14 µs | 67 | −14%, −8% |
| tabular-lbfgs | 7.5 / 10 it | 2.3 | 5 µs | 57 | −27%, −6% |
| classification | 4.4 | 2.8 | 6 µs | 63 | −12%, −16% |
| gru | 8097 | 2995 | 3.2 ms | 584 | −24%, −36% |
| gru-ragged | 7392 | 2984 | 1.6 ms | 638 | −29%, −33% |
| lstm | 10613 | 3902 | 4.1 ms | 572 | −36%, −37% |
| bigru-per-step | 2416 | 1048 | 0.45 ms | 506 | −23%, −27% |
| transformer | 1365 | 605 | 0.57 ms | 204 | −15%, −12% |

The fingerprints are identical with the blocked kernels, as the grad test
of the kernels says they must be.

The tabular models are fast: ds's default MLP trains 100 epochs on 10 000
rows in about 2.5 s. The sequence models carry the cost: a GRU of 64 units
over 100 steps takes about 6 s per epoch per thousand sequences.

## Where the time goes

A whole run of the workload (training and prediction) under V8's profiler,
grad from source with the blocked kernels, self time grouped:

| | GRU | transformer |
|---|---|---|
| matrix products (forward and backward) | 66% | 47% |
| other grad ops (elementwise, softmax, reductions) | 17% | 28% |
| strided copies (slices, transposes) | 7% | 12% |
| running the plan, node by node | 7% | 6% |
| garbage collector | 1% | 2% |
| nn, opt, proba | 1% | 1% |

The products of a recurrent step are small (32 × 64 · 64 × 192): the
kernel runs at 1.0–1.2 GFLOP/s in plain JavaScript, where this CPU's
vector units could do several times that. On the small tabular models a
share goes to per-batch work instead: drawing dropout masks (about 7%), and
gathering the batch.

## Memory

- **Training a sequence model keeps every step.** A GRU of 64 units at
  batch 32 holds about 2.2 MB per step: 166 MB at 50 steps, 498 MB at 200,
  949 MB at 400, so about 2.3 GB at 1000. Backpropagation through time has
  to keep each step's activations, but grad's plan keeps a buffer for the
  value and the gradient of every node: about 140 vectors of 64 per step
  and row, where the GRU needs a handful. That, not speed, is what limits
  the sequence lengths nn can train on.
- **Prediction memory follows the chunk.** `predict` runs 128 rows at a
  time. For the GRU, chunks of 8, 32, 128 and 256 all predict at
  3.0–3.1 ms per sequence, but peak memory goes from 117 to 204, 350 and
  620 MB. The tabular models and the transformer are equally flat in speed.

## What to do next, in order

1. **Blocked matrix kernels.** Done in grad 0.4.1: a GRU or LSTM trains a
   quarter to a third faster, and the bits do not change. The batched
   kernels (attention) are not blocked yet. They are the transformer's
   largest share.
2. **Buffer reuse in grad's plans.** Free a node's value once the last node
   that reads it has run, and gradients likewise. Forward-only plans
   (prediction) then need memory for a few steps instead of all of them.
   Training keeps what the backward pass reads. The arithmetic does not
   change, so the fingerprints must not either. This addresses the memory
   limit above.
3. **Prediction chunk by elements, not rows**: rows × steps per chunk
   bounded, so a long sequence does not take 128 rows' worth of memory. It
   is a small change in nn. It is moot if item 2 lands.
4. **Workers.** Data-parallel training (a batch split across workers, the
   gradients summed) is the largest speed lever left, up to the number of
   cores. Summing per-worker gradients changes the order of the sums. The
   result would be deterministic for a fixed number of workers, but not bit
   for bit the one-thread result. It would need its own reference check,
   and it is a project on its own in the browser. Workers for independent
   fits (ensembles, cross-validation folds) have none of that cost and
   could come first.
5. **WebAssembly SIMD kernels.** These are float64 (f64x2), so the exact
   checks stay. The products are two thirds of the recurrent time. A 2–3×
   faster kernel would take a GRU epoch down by about half. This needs a
   build step grad does not have today.
6. **Iterable batches** (data that does not fit in memory). The data is
   not the memory problem: 1000 sequences of 100 × 10 are 8 MB. The plans
   are (item 2).

No browser harness yet. The same workloads can run in a page once
responsiveness during `fit` needs measuring. `fit` already yields every
epoch.
