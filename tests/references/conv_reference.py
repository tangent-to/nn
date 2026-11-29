"""PyTorch float64 references for nn's 1D convolution and pooling:
torch.nn.functional.conv1d (kernel sizes, strides, dilations, 'valid' and
'same' padding, several channels, an activation, no bias), max_pool1d and
avg_pool1d (padding 0, floor mode).

Every sequence runs ALONE (a batch of one, its own length). 'same' cases mix
lengths, which nn runs as one padded, masked batch; the others share one
length. The objective is L = sum over sequences of sum(weight * output), and
torch's autograd gives its gradient for the input of every sequence and for
the weights.

Layout, nn's (x @ W): W [kernelSize, F, filters], torch's weight [filters, F,
kernelSize] permuted (2, 1, 0); b [filters]. Shapes are all different, so a
transposed layout cannot pass.

Writes tests/fixtures/conv-cases.json and tests/fixtures/conv-torch.json.
"""
import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures")
rng = np.random.default_rng(20261201)
# torch notes that an even 'same' kernel pads a copy of the input; it is what we want.
warnings.filterwarnings("ignore", message="Using padding='same'")

cases, results = [], []
ACT = {"linear": lambda z: z, "tanh": torch.tanh, "relu": torch.relu}


def run(x, kind, args, params):
    """One sequence x [L, F] to the layer's output [L', out]."""
    xt = x.T.unsqueeze(0)  # torch's [1, F, L]
    if kind == "conv1d":
        weight = params["W"].permute(2, 1, 0)
        pad = "same" if args["padding"] == "same" else 0
        z = F.conv1d(xt, weight, params.get("b"), stride=args["stride"], padding=pad, dilation=args["dilation"])
        z = ACT[args["activation"]](z)
    elif kind == "maxPool1d":
        z = F.max_pool1d(xt, args["size"], args["stride"])
    else:
        z = F.avg_pool1d(xt, args["size"], args["stride"])
    return z[0].T


def add(name, kind, features, args, lengths, params=None):
    seqs = [rng.normal(0, 1, size=(L, features)) for L in lengths]
    p = {k: torch.tensor(v, requires_grad=True) for k, v in (params or {}).items()}
    xs = [torch.tensor(s, requires_grad=True) for s in seqs]
    outs = [run(x, kind, args, p) for x in xs]
    weights = [rng.normal(0, 1, size=tuple(o.shape)) for o in outs]
    L = sum((torch.tensor(w) * o).sum() for w, o in zip(weights, outs))
    L.backward()
    cases.append({"name": name, "kind": kind, "features": features, "args": args,
                  "x": [s.tolist() for s in seqs], "weight": [w.tolist() for w in weights],
                  "params": {k: {"data": v.ravel().tolist(), "shape": list(v.shape)} for k, v in (params or {}).items()}})
    results.append({"name": name, "objective": L.item(), "output": [o.detach().numpy().tolist() for o in outs],
                    "gradX": [x.grad.numpy().tolist() for x in xs],
                    "grads": {k: {"data": v.grad.numpy().ravel().tolist(), "shape": list(v.shape)} for k, v in p.items()}})


def conv(name, F_, filters, k, lengths, stride=1, padding="valid", dilation=1, activation="linear", bias=True):
    params = {"W": rng.normal(0, 0.5, size=(k, F_, filters))}
    if bias:
        params["b"] = rng.normal(0, 0.3, size=filters)
    args = {"filters": filters, "kernelSize": k, "stride": stride, "padding": padding, "dilation": dilation,
            "activation": activation, "useBias": bias}
    add(name, "conv1d", F_, args, lengths, params)


conv("conv_k3", 2, 3, 3, [11, 11])
conv("conv_k5_stride2", 3, 4, 5, [17, 17], stride=2)
conv("conv_k3_dilation2", 2, 5, 3, [13, 13], dilation=2)
conv("conv_k4_stride3_dilation2", 3, 2, 4, [19, 19], stride=3, dilation=2)
conv("conv_pointwise", 4, 3, 1, [6, 6, 6])
conv("conv_one_filter_tanh", 1, 1, 7, [23, 23], stride=2, activation="tanh")
conv("conv_no_bias", 3, 5, 2, [8, 8], bias=False)
conv("conv_same_k3", 2, 3, 3, [9, 6, 4], padding="same")
conv("conv_same_even_k4", 3, 2, 4, [10, 7, 3], padding="same")
conv("conv_same_k3_dilation3", 2, 4, 3, [12, 5, 2], padding="same", dilation=3)
conv("conv_same_k2_dilation2_tanh", 4, 3, 2, [8, 8, 5], padding="same", dilation=2, activation="tanh")

for name, kind, size, stride, L in [("max_pool_2", "maxPool1d", 2, 2, 11), ("max_pool_3_stride2", "maxPool1d", 3, 2, 12),
                                    ("max_pool_4_stride3", "maxPool1d", 4, 3, 11), ("max_pool_3_stride1", "maxPool1d", 3, 1, 7),
                                    ("avg_pool_2", "avgPool1d", 2, 2, 11), ("avg_pool_3_stride2", "avgPool1d", 3, 2, 12),
                                    ("avg_pool_4_stride3", "avgPool1d", 4, 3, 11), ("avg_pool_5_stride1", "avgPool1d", 5, 1, 9)]:
    add(name, kind, 3, {"size": size, "stride": stride}, [L, L])

meta = {"generator": "conv_reference.py", "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "dtype": "float64"}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "conv-cases.json"), "w") as f:
    json.dump({"meta": meta, "cases": cases}, f)
with open(os.path.join(OUT, "conv-torch.json"), "w") as f:
    json.dump({"meta": meta, "results": results}, f)
print(f"{len(cases)} cases written")
