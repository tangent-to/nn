"""PyTorch float64 references for nn's classification and normalization pieces:
softmax on the last axis, weighted cross-entropy on logits (class labels and
probability rows), layer normalization, and embeddings.

Every case is an objective L whose value and gradient (for every parameter
and differentiated input) torch's autograd gives:

  softmax        L = sum(weight * softmax(z, -1))                 grad wrt z
  crossEntropy   L = sum_i w_i * CE(z_i, y_i) / sum_i w_i          grad wrt z, and wrt W, b for z = X W + b
  layerNorm      L = sum(weight * layer_norm(x) * gamma + beta)   grad wrt x, gamma, beta (eps 1e-5)
  embedding      L = sum(weight * table[index])                   grad wrt table

Writes tests/fixtures/layers-cases.json and tests/fixtures/layers-torch.json.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures")
rng = np.random.default_rng(20261129)


def enc(a):
    a = np.asarray(a, dtype=np.float64)
    return {"data": a.ravel().tolist(), "shape": list(a.shape)}


def leaf(a):
    return torch.tensor(np.asarray(a, dtype=np.float64), requires_grad=True)


cases, results = [], []


def add(name, kind, inputs, args, value, grads, output=None):
    cases.append({"name": name, "kind": kind, "inputs": {k: enc(v) for k, v in inputs.items()}, "args": args})
    r = {"name": name, "value": float(value), "grads": {k: enc(g) for k, g in grads.items()}}
    if output is not None:
        r["output"] = enc(output)
    results.append(r)


# softmax on the last axis, ranks 2 and 3, with a wide range of logits.
# softmax_overflow: logits near 1000, where exp overflows unless shifted.
for name, shape, scale in [("softmax_rows", (5, 4), 1.0), ("softmax_large_logits", (3, 6), 40.0), ("softmax_sequence", (2, 3, 5), 2.0),
                           ("softmax_overflow", (3, 4), 5.0)]:
    z = rng.normal(0, scale, size=shape) + (1000.0 if "overflow" in name else 0.0)
    w = rng.normal(0, 1, size=shape)
    zt = leaf(z)
    out = torch.softmax(zt, dim=-1)
    L = (torch.tensor(w) * out).sum()
    L.backward()
    add(name, "softmax", {"z": z, "weight": w}, {}, L.item(), {"z": zt.grad.numpy()}, out.detach().numpy())

# cross-entropy on logits, class labels with sample weights (one zero), and soft labels.
for name, n, k, soft in [("ce_labels", 7, 4, False), ("ce_two_classes", 6, 2, False), ("ce_soft_labels", 5, 3, True), ("ce_large_logits", 4, 5, False),
                         ("ce_overflow", 4, 3, False)]:
    scale = 30.0 if "large" in name else 1.5
    z = rng.normal(0, scale, size=(n, k)) + (1000.0 if "overflow" in name else 0.0)
    w = rng.uniform(0.2, 2.0, size=n)
    w[1] = 0.0
    if soft:
        p = rng.uniform(0, 1, size=(n, k))
        y = p / p.sum(axis=1, keepdims=True)
        target = torch.tensor(y)
    else:
        y = rng.integers(0, k, size=n).astype(np.float64)
        target = torch.tensor(y.astype(np.int64))
    zt = leaf(z)
    per = F.cross_entropy(zt, target, reduction="none")
    L = (torch.tensor(w) * per).sum() / torch.tensor(w).sum()
    L.backward()
    add(name, "crossEntropy", {"z": z, "y": y, "w": w}, {"soft": soft}, L.item(), {"z": zt.grad.numpy()})

# cross-entropy through a dense layer: the gradient on W and b.
X = rng.normal(0, 1, size=(8, 3))
W = rng.normal(0, 0.7, size=(3, 4))
b = rng.normal(0, 0.3, size=4)
y = rng.integers(0, 4, size=8).astype(np.float64)
w = rng.uniform(0.5, 1.5, size=8)
Wt, bt = leaf(W), leaf(b)
per = F.cross_entropy(torch.tensor(X) @ Wt + bt, torch.tensor(y.astype(np.int64)), reduction="none")
L = (torch.tensor(w) * per).sum() / torch.tensor(w).sum()
L.backward()
add("ce_dense", "crossEntropyDense", {"X": X, "W": W, "b": b, "y": y, "w": w}, {}, L.item(), {"W": Wt.grad.numpy(), "b": bt.grad.numpy()})

# layer normalization over the last axis.
for name, shape in [("layer_norm_rows", (6, 5)), ("layer_norm_sequence", (2, 4, 3)), ("layer_norm_offset", (3, 4))]:
    x = rng.normal(0, 1, size=shape)
    if "offset" in name:
        x = x * 1e-3 + 1e3  # a large mean and a small spread
    d = shape[-1]
    gamma = rng.normal(1, 0.3, size=d)
    beta = rng.normal(0, 0.3, size=d)
    wgt = rng.normal(0, 1, size=shape)
    xt, gt, bt2 = leaf(x), leaf(gamma), leaf(beta)
    out = F.layer_norm(xt, (d,), gt, bt2, eps=1e-5)
    L = (torch.tensor(wgt) * out).sum()
    L.backward()
    add(name, "layerNorm", {"x": x, "gamma": gamma, "beta": beta, "weight": wgt}, {"epsilon": 1e-5}, L.item(),
        {"x": xt.grad.numpy(), "gamma": gt.grad.numpy(), "beta": bt2.grad.numpy()}, out.detach().numpy())

# embeddings: an index of rank 1 and of rank 2, with repeats.
for name, vocab, dim, ishape in [("embedding_rows", 6, 3, (7,)), ("embedding_sequence", 5, 4, (3, 4))]:
    table = rng.normal(0, 1, size=(vocab, dim))
    index = rng.integers(0, vocab, size=ishape)
    wgt = rng.normal(0, 1, size=ishape + (dim,))
    tt = leaf(table)
    out = F.embedding(torch.tensor(index), tt)
    L = (torch.tensor(wgt) * out).sum()
    L.backward()
    add(name, "embedding", {"table": table, "index": index.astype(np.float64), "weight": wgt}, {}, L.item(),
        {"table": tt.grad.numpy()}, out.detach().numpy())

meta = {"generator": "layers_reference.py", "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "dtype": "float64"}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "layers-cases.json"), "w") as f:
    json.dump({"meta": meta, "cases": cases}, f)
with open(os.path.join(OUT, "layers-torch.json"), "w") as f:
    json.dump({"meta": meta, "results": results}, f)
print(f"{len(cases)} cases written")
