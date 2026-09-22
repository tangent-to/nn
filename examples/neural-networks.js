// ---
// title: A network that knows what it does not know
// id: nn-neural-networks
// ---

// %% [markdown]
/*
`@tangent.to/nn` builds a network as a graph of layers, the way Keras does,
and hands the graph to `@tangent.to/grad` to differentiate. Nothing in it has
a hand-written backward pass. This notebook fits a two-branch network with a
learned dropout rate and a head that predicts its own noise, then reads the
two kinds of uncertainty off it.
*/

// %% [javascript]
import nn from "@tangent.to/nn";
import Plot from "@observablehq/plot";

// %% [markdown]
/*
## A problem with a known answer

Two groups of inputs, a smooth response that depends on both, and noise whose
size depends on the first input. The network has to learn the mean and the
noise; we know both, so we can check.
*/

// %% [javascript]
const n = 400;
let s = 7;
const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) - 0.5;
const X = Array.from({ length: n }, () => [u(), u(), u(), u()]);
const mean = ([a, b, c]) => Math.sin(3 * a) + b * b - 0.5 * c;
const sd = ([a]) => 0.05 + 0.3 * (a + 0.5);            // noise grows with the first input
const y = X.map((r) => mean(r) + sd(r) * (u() + u() + u()) * 2);
({ rows: n, features: 4 });

// %% [markdown]
/*
## Two branches, a learned dropout, a Gaussian head

`nn.slice` splits the features, each branch gets its own dense layer,
`nn.concat` joins them. `concreteDropout` wraps the dense layer it feeds and
learns how much to drop (Gal, Hron and Kendall, 2017). The output has two
columns, `[mean, log sd]`, and the loss is the Gaussian negative
log-likelihood on proba's density.
*/

// %% [javascript]
const x = nn.input(4);
const left = nn.dense(16, { activation: "tanh" })(nn.slice(x, 0, 2));
const right = nn.dense(8, { activation: "tanh" })(nn.slice(x, 2, 2));
const h = nn.concreteDropout(nn.dense(16, { activation: "tanh" }))(nn.concat([left, right]));
const out = nn.dense(2)(h);
const model = nn.model(x, out, { loss: "gaussianNLL", normalizeY: true, seed: 1 });
model.summary();

// %% [markdown]
/*
## Fit

`fit` is asynchronous and yields between epochs, so the page stays alive; a
validation split and early stopping decide when to stop.
*/

// %% [javascript]
const history = await model.fit(X, y, {
  epochs: 300, batchSize: 32, learningRate: 0.005, validationSplit: 0.2,
  callbacks: [nn.callbacks.earlyStopping({ patience: 30 })],
});
({ epochs: history.epochs, loss: history.loss.at(-1).toFixed(3), valLoss: history.valLoss.at(-1).toFixed(3), stopped: history.stopped });

// %% [javascript]
Plot.plot({
  height: 220, x: { label: "epoch" }, y: { label: "negative log-likelihood" },
  marks: [
    Plot.lineY(history.loss, { stroke: "#111" }),
    Plot.lineY(history.valLoss, { stroke: "#8a8a8a" }),
  ],
});

// %% [markdown]
/*
## Two uncertainties

`predict(X, { samples })` runs the network with dropout on, many times. The
spread of the means is the epistemic part, what the network is unsure of;
the noise column is the aleatoric part, what the data are noisy by. Here the
truth is known: the aleatoric standard deviation should follow the first
input, from about 0.05 to about 0.35.
*/

// %% [javascript]
const grid = Array.from({ length: 40 }, (_, i) => [-0.5 + i / 39, 0, 0, 0]);
const p = model.predict(grid, { samples: 100, seed: 2 });
Plot.plot({
  height: 260, x: { label: "first input" }, y: { label: "standard deviation" },
  marks: [
    Plot.lineY(grid.map((r, i) => ({ a: r[0], v: sd(r) })), { x: "a", y: "v", stroke: "#8a8a8a", strokeDasharray: "4 3" }),
    Plot.lineY(grid.map((r, i) => ({ a: r[0], v: p.aleatoric[i] })), { x: "a", y: "v", stroke: "#111" }),
    Plot.lineY(grid.map((r, i) => ({ a: r[0], v: p.epistemic[i] })), { x: "a", y: "v", stroke: "#c33" }),
  ],
});

// %% [markdown]
/*
Grey dashed is the true noise, black the learned aleatoric part, red the
epistemic part. And the learned dropout rate is a number you can read:
*/

// %% [javascript]
model.summary();

// %% [markdown]
/*
## A model is data

`JSON.stringify(model)` writes the architecture and the weights; `nn.fromJSON`
reads them back, in an app, with nothing to refit.
*/

// %% [javascript]
const again = nn.fromJSON(JSON.parse(JSON.stringify(model)));
({ same: again.predict(X.slice(0, 3)).every((v, i) => v === model.predict(X.slice(0, 3))[i]), bytes: JSON.stringify(model).length });
