"""PyTorch float64 references for nn's attention layers: multi-head
self-attention (torch.nn.MultiheadAttention), the transformer encoder block
(torch.nn.TransformerEncoderLayer, dropout 0, post- and pre-norm),
sinusoidal positional encoding, and pooling over the steps.

As for the recurrent layers, every sequence runs ALONE (batch of one, its own
length), which a padded, masked batch in nn has to reproduce; the objective is
L = sum over sequences of sum(weight * output), and its gradient is taken for
every parameter.

Layout, nn's (x @ W): attention Wq, Wk, Wv, Wo [d, d] and bq, bk, bv, bo [d]
(torch's in_proj_weight rows split in three, transposed); the encoder's
attention/*, ff1/W [d, f], ff1/b, ff2/W [f, d], ff2/b, norm1/gamma, norm1/beta,
norm2/gamma, norm2/beta.

Writes tests/fixtures/attention-cases.json and tests/fixtures/attention-torch.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures")
rng = np.random.default_rng(20261130)


def normal(*shape, scale=0.5):
    return rng.normal(0.0, scale, size=shape)


def attention_params(d):
    return {"Wq": normal(d, d), "Wk": normal(d, d), "Wv": normal(d, d), "Wo": normal(d, d),
            "bq": normal(d, scale=0.2), "bk": normal(d, scale=0.2), "bv": normal(d, scale=0.2), "bo": normal(d, scale=0.2)}


def encoder_params(d, f):
    p = {f"attention/{k}": v for k, v in attention_params(d).items()}
    p.update({"ff1/W": normal(d, f), "ff1/b": normal(f, scale=0.2), "ff2/W": normal(f, d), "ff2/b": normal(d, scale=0.2),
              "norm1/gamma": normal(d, scale=0.3) + 1, "norm1/beta": normal(d, scale=0.3),
              "norm2/gamma": normal(d, scale=0.3) + 1, "norm2/beta": normal(d, scale=0.3)})
    return p


def mha_weights(lv, prefix=""):
    g = lambda k: lv[prefix + k]
    return {"in_proj_weight": torch.cat([g("Wq").T, g("Wk").T, g("Wv").T], 0),
            "in_proj_bias": torch.cat([g("bq"), g("bk"), g("bv")], 0),
            "out_proj.weight": g("Wo").T, "out_proj.bias": g("bo")}


def run_layer(spec, lv, x):
    """One layer of a stack on one sequence `x` [1, L, d_in]."""
    kind = spec["kind"]
    d = x.shape[-1]
    if kind == "attention":
        mod = torch.nn.MultiheadAttention(d, spec["heads"], batch_first=True)
        return torch.func.functional_call(mod, mha_weights(lv), (x, x, x), {"need_weights": False})[0]
    if kind == "encoder":
        act = F.relu if spec["activation"] == "relu" else (lambda v: F.gelu(v, approximate="tanh"))
        mod = torch.nn.TransformerEncoderLayer(d, spec["heads"], spec["ff"], dropout=0.0, activation=act,
                                               batch_first=True, norm_first=spec["normFirst"], layer_norm_eps=1e-5)
        mod.eval()
        w = {f"self_attn.{k}": v for k, v in mha_weights(lv, "attention/").items()}
        w.update({"linear1.weight": lv["ff1/W"].T, "linear1.bias": lv["ff1/b"], "linear2.weight": lv["ff2/W"].T,
                  "linear2.bias": lv["ff2/b"], "norm1.weight": lv["norm1/gamma"], "norm1.bias": lv["norm1/beta"],
                  "norm2.weight": lv["norm2/gamma"], "norm2.bias": lv["norm2/beta"]})
        return torch.func.functional_call(mod, w, (x,))
    if kind == "positional":
        L = x.shape[1]
        pos = torch.arange(L, dtype=torch.float64)[:, None]
        i = torch.arange(0, d, 2, dtype=torch.float64)
        angle = pos / torch.pow(torch.tensor(10000.0), i / d)
        pe = torch.zeros(L, d)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle[:, : d // 2])
        return x + pe[None]
    if kind == "pool":
        return x.mean(dim=1) if spec["mode"] == "mean" else x.max(dim=1).values
    if kind == "dense":
        return x @ lv["W"] + lv["b"]
    raise ValueError(kind)


def case(name, layers, f, lengths):
    params = []
    d = f
    for spec in layers:
        if spec["kind"] == "attention":
            params.append(attention_params(d))
        elif spec["kind"] == "encoder":
            params.append(encoder_params(d, spec["ff"]))
        elif spec["kind"] == "dense":
            params.append({"W": normal(d, spec["units"]), "b": normal(spec["units"], scale=0.2)})
            d = spec["units"]
        else:
            params.append({})
    xs = [normal(L, f, scale=1.0) for L in lengths]
    pooled = any(s["kind"] == "pool" for s in layers)
    weights = [normal(d, scale=1.0) if pooled else normal(L, d, scale=1.0) for L in lengths]
    leaves = [{k: torch.tensor(v, requires_grad=True) for k, v in p.items()} for p in params]
    total = torch.zeros(())
    outputs = []
    for x, w in zip(xs, weights):
        h = torch.tensor(x)[None]
        for spec, lv in zip(layers, leaves):
            h = run_layer(spec, lv, h)
        out = h[0]
        outputs.append(out.detach().numpy().tolist())
        total = total + (torch.tensor(w) * out).sum()
    total.backward()
    enc = lambda a: {"data": np.asarray(a).ravel().tolist(), "shape": list(np.asarray(a).shape)}
    spec = {"name": name, "features": f, "lengths": lengths, "layers": layers, "x": [x.tolist() for x in xs],
            "params": [{k: enc(v) for k, v in p.items()} for p in params], "weight": [w.tolist() for w in weights]}
    result = {"name": name, "output": outputs, "objective": float(total),
              "grads": [{k: enc(v.grad.numpy()) for k, v in lv.items()} for lv in leaves]}
    return spec, result


ATT = lambda heads: {"kind": "attention", "heads": heads}
ENC = lambda heads, ff, norm_first=False, act="relu": {"kind": "encoder", "heads": heads, "ff": ff, "normFirst": norm_first, "activation": act}
CASES = [
    ("attention_two_heads", [ATT(2)], 4, [5, 2, 4, 1]),
    ("attention_one_head", [ATT(1)], 3, [3, 6, 2]),
    ("attention_equal_lengths", [ATT(2)], 4, [3, 3]),
    ("encoder_post_norm", [ENC(2, 6)], 4, [5, 2, 4, 1]),
    ("encoder_pre_norm_gelu", [ENC(2, 5, True, "gelu")], 4, [4, 1, 3]),
    ("encoder_stacked_pooled", [{"kind": "positional"}, ENC(2, 6), ENC(1, 3, True), {"kind": "pool", "mode": "mean"}, {"kind": "dense", "units": 2}], 4, [6, 2, 4, 1]),
    ("attention_max_pool", [ATT(3), {"kind": "pool", "mode": "max"}], 6, [4, 2, 5]),
]

specs, results = [], []
for c in CASES:
    s, r = case(*c)
    specs.append(s)
    results.append(r)

meta = {"generator": "attention_reference.py", "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "dtype": "float64",
        "objective": "L = sum over sequences of sum(weight * output), each sequence run alone"}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "attention-cases.json"), "w") as f:
    json.dump({"meta": meta, "cases": specs}, f)
with open(os.path.join(OUT, "attention-torch.json"), "w") as f:
    json.dump({"meta": meta, "results": results}, f)
print(f"{len(specs)} cases written")
