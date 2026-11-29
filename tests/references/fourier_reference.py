"""PyTorch float64 references for nn's random Fourier features (Tancik et
al., 2020): out = [cos(2 pi x B), sin(2 pi x B)] on the last axis, B [d, m].

The angle is reduced exactly first, u - round(u) with u = x B (periodicity,
no rounding), so cases with |x B| ~ 1e5 test the reduction rather than the
rounding of 2 pi u; round has no gradient, so d/du is -2 pi sin(2 pi u) and
2 pi cos(2 pi u). The objective is L = sum(weight * out), and torch's autograd
gives its gradient for x and for B (the layer learns B when learnable).

Writes tests/fixtures/fourier-cases.json and tests/fixtures/fourier-torch.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures")
rng = np.random.default_rng(20261202)


def enc(a):
    a = np.asarray(a, dtype=np.float64)
    return {"data": a.ravel().tolist(), "shape": list(a.shape)}


cases, results = [], []
# name, x shape (rows, or rows x steps, then d), m, scale of B, spread of x
for name, xshape, m, scale, spread in [("fourier_d2_m4", (6, 2), 4, 1.0, 1.0), ("fourier_d3_m5_scale10", (5, 3), 5, 10.0, 1.0),
                                       ("fourier_d1_m6", (7, 1), 6, 3.0, 2.0), ("fourier_sequence", (2, 3, 2), 3, 2.0, 1.0),
                                       ("fourier_large_angles", (5, 1), 4, 100.0, 1000.0)]:
    x = rng.normal(0, spread, size=xshape)
    B = rng.normal(0, scale, size=(xshape[-1], m))
    weight = rng.normal(0, 1, size=xshape[:-1] + (2 * m,))
    xt = torch.tensor(x, requires_grad=True)
    Bt = torch.tensor(B, requires_grad=True)
    u = xt @ Bt
    r = u - torch.round(u)
    out = torch.cat([torch.cos(2 * math.pi * r), torch.sin(2 * math.pi * r)], dim=-1)
    L = (torch.tensor(weight) * out).sum()
    L.backward()
    cases.append({"name": name, "inputs": {"x": enc(x), "B": enc(B), "weight": enc(weight)}, "args": {"m": m}})
    results.append({"name": name, "value": L.item(), "output": enc(out.detach().numpy()),
                    "grads": {"x": enc(xt.grad.numpy()), "B": enc(Bt.grad.numpy())}})

meta = {"generator": "fourier_reference.py", "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "dtype": "float64"}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "fourier-cases.json"), "w") as f:
    json.dump({"meta": meta, "cases": cases}, f)
with open(os.path.join(OUT, "fourier-torch.json"), "w") as f:
    json.dump({"meta": meta, "results": results}, f)
print(f"{len(cases)} cases written")
