# @tangent.to/nn

Neural networks on the tangent tape. A functional layer API in the spirit of
Keras, with branches, dropout and concrete dropout, differentiated by
[grad](https://github.com/tangent-to/grad), trained with
[opt](https://github.com/tangent-to/opt), and exportable as one JSON file for
an app.

**Status: in design.** Nothing ships yet. The design note is
[`docs/DESIGN-0.1.md`](docs/DESIGN-0.1.md); it records what the package is
for, what it borrows from the rest of the suite rather than rewriting, the two
releases of grad it depends on, and the order of work.

```js
import nn from "@tangent.to/nn";

const x    = nn.input(37);
const soil = nn.dense(32, { activation: "relu" })(nn.slice(x, 0, 24));
const leaf = nn.dense(16, { activation: "relu" })(nn.slice(x, 24, 12));
const h    = nn.concreteDropout(nn.dense(32, { activation: "tanh" }))(
               nn.concat([soil, leaf, nn.slice(x, 36, 1)]));
const out  = nn.dense(2)(h);                              // [mean, log sd]

const model = nn.model(x, out, { loss: nn.losses.gaussianNLL, normalizeY: true, seed: 42 });
await model.fit(X, y, { optimizer: "lbfgs" });            // small data: full batch
model.predict(Xnew, { samples: 200 });                    // { mean, std, epistemic, aleatoric }
```

Part of the [tangent suite](https://github.com/tangent-to). GPL-3.0, like
[mc](https://github.com/tangent-to/mc) and [ds](https://github.com/tangent-to/ds).
