"""PyTorch float64 references for nn's recurrent layers.

Every sequence of a case is run ALONE through torch (batch of one, its own
length, no padding), so the fixture is what a padded, masked batch in nn has to
reproduce. The objective is L = sum(weight * output) over the valid outputs,
summed over the sequences; its gradient with respect to every parameter is
torch's autograd.

Layout, nn's (x @ W, rows are the batch):
  GRU   W = weight_ih.T [F, 3H], U = weight_hh.T [H, 3H], bW = bias_ih, bU = bias_hh,
        gates r, z, n as torch orders them
  LSTM  W = weight_ih.T [F, 4H], U = weight_hh.T [H, 4H], b = bias_ih + bias_hh,
        gates i, f, g, o
  dense W = weight.T, b = bias

Writes tests/fixtures/rnn-cases.json (inputs, parameters, weights) and
tests/fixtures/rnn-torch.json (outputs and gradients).
"""
import json
import os
import sys

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures")
rng = np.random.default_rng(20261128)


def normal(*shape, scale=0.5):
    return rng.normal(0.0, scale, size=shape)


def make_layer(cell, f, h):
    gates = 3 if cell == "gru" else 4
    p = {"W": normal(f, gates * h), "U": normal(h, gates * h)}
    if cell == "gru":
        p["bW"] = normal(gates * h, scale=0.2)
        p["bU"] = normal(gates * h, scale=0.2)
    else:
        p["b"] = normal(gates * h, scale=0.2)
    return p


def torch_bidirectional(cell, p, f, h):
    """A bidirectional torch.nn.GRU/LSTM on nn-layout parameters `forward/*`
    and `backward/*`: outputs [1, L, 2h], the backward half aligned in time."""
    mod = (torch.nn.GRU if cell == "gru" else torch.nn.LSTM)(f, h, batch_first=True, bidirectional=True)
    leaves = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}

    def run(x):
        weights = {}
        for direction, suffix in (("forward", ""), ("backward", "_reverse")):
            g = lambda k: leaves[f"{direction}/{k}"]
            if cell == "gru":
                b_ih, b_hh = g("bW"), g("bU")
            else:
                b_ih, b_hh = g("b"), torch.zeros_like(g("b"))
            weights.update({f"weight_ih_l0{suffix}": g("W").T, f"weight_hh_l0{suffix}": g("U").T,
                            f"bias_ih_l0{suffix}": b_ih, f"bias_hh_l0{suffix}": b_hh})
        return torch.func.functional_call(mod, weights, (x,))[0]
    return leaves, run


def torch_cell(cell, p, f, h):
    """A torch.nn.GRU/LSTM run on parameters `p` (nn layout) held as leaves, so
    autograd's gradient lands on the nn-layout tensors."""
    mod = (torch.nn.GRU if cell == "gru" else torch.nn.LSTM)(f, h, batch_first=True)
    leaves = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}

    def run(x):
        if cell == "gru":
            b_ih, b_hh = leaves["bW"], leaves["bU"]
        else:
            # torch's two LSTM biases only ever appear summed.
            b_ih, b_hh = leaves["b"], torch.zeros_like(leaves["b"])
        weights = {"weight_ih_l0": leaves["W"].T, "weight_hh_l0": leaves["U"].T,
                   "bias_ih_l0": b_ih, "bias_hh_l0": b_hh}
        return torch.func.functional_call(mod, weights, (x,))[0]  # [1, L, h]
    return leaves, run


def dense_leaves(p):
    return {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}


def case(name, layers, f, lengths, head=None):
    """`layers`: [(cell, units, returnSequences[, bidirectional])], the last one decides the output."""
    layers = [tuple(l) + (False,) * (4 - len(l)) for l in layers]
    params = []
    d = f
    for cell, units, _, bidir in layers:
        if bidir:
            fw, bw = make_layer(cell, d, units), make_layer(cell, d, units)
            params.append({**{f"forward/{k}": v for k, v in fw.items()}, **{f"backward/{k}": v for k, v in bw.items()}})
        else:
            params.append(make_layer(cell, d, units))
        d = units * (2 if bidir else 1)
    if head is not None:
        params.append({"W": normal(d, head), "b": normal(head, scale=0.2)})
    xs = [normal(L, f, scale=1.0) for L in lengths]
    last_seq = layers[-1][2]
    out_width = head if head is not None else layers[-1][1] * (2 if layers[-1][3] else 1)
    weights = [normal(L, out_width, scale=1.0) if last_seq else normal(out_width, scale=1.0) for L in lengths]

    # torch: leaves per layer, then each sequence alone.
    runs = []
    leaves = []
    d = f
    for (cell, units, _, bidir), p in zip(layers, params):
        lv, run = (torch_bidirectional if bidir else torch_cell)(cell, p, d, units)
        leaves.append(lv)
        runs.append(run)
        d = units * (2 if bidir else 1)
    if head is not None:
        leaves.append(dense_leaves(params[-1]))
    total = torch.zeros(())
    outputs = []
    for x, w in zip(xs, weights):
        hseq = torch.tensor(x)[None]
        for k, (cell, units, ret, bidir) in enumerate(layers):
            hseq = runs[k](hseq)
            if not ret:
                # The backward direction ends at the first step.
                hseq = torch.cat([hseq[:, -1:, :units], hseq[:, :1, units:]], dim=2) if bidir else hseq[:, -1:, :]
        out = hseq[0] if last_seq else hseq[0, -1]
        if head is not None:
            out = out @ leaves[-1]["W"] + leaves[-1]["b"]
        outputs.append(out.detach().numpy().tolist())
        total = total + (torch.tensor(w) * out).sum()
    total.backward()
    grads = [{k: v.grad.numpy() for k, v in lv.items()} for lv in leaves]

    enc = lambda a: {"data": np.asarray(a).ravel().tolist(), "shape": list(np.asarray(a).shape)}
    spec = {
        "name": name,
        "features": f,
        "lengths": lengths,
        "layers": [{"cell": c, "units": u, "returnSequences": r, "bidirectional": b} for c, u, r, b in layers],
        "head": head,
        "x": [x.tolist() for x in xs],
        "params": [{k: enc(v) for k, v in p.items()} for p in params],
        "weight": [w.tolist() for w in weights],
    }
    result = {"name": name, "output": outputs, "objective": float(total), "grads": [{k: enc(v) for k, v in g.items()} for g in grads]}
    return spec, result


CASES = [
    ("gru_last", [("gru", 4, False)], 3, [5, 2, 4, 1]),
    ("gru_sequence", [("gru", 4, True)], 3, [5, 2, 4, 1]),
    ("gru_equal_lengths", [("gru", 4, True)], 3, [4, 4, 4]),
    ("gru_long", [("gru", 5, False)], 2, [12, 7, 9]),
    ("gru_stacked", [("gru", 4, True), ("gru", 3, False)], 3, [5, 2, 4, 1]),
    ("gru_dense_head", [("gru", 4, False)], 3, [5, 2, 4, 1], 2),
    ("lstm_last", [("lstm", 4, False)], 3, [5, 2, 4, 1]),
    ("lstm_sequence", [("lstm", 4, True)], 3, [5, 2, 4, 1]),
    ("lstm_stacked", [("lstm", 4, True), ("lstm", 3, False)], 3, [5, 2, 4, 1]),
    ("gru_then_lstm", [("gru", 4, True), ("lstm", 3, True)], 2, [6, 3, 1]),
    ("bigru_last", [("gru", 3, False, True)], 2, [5, 2, 4]),
    ("bilstm_sequence", [("lstm", 3, True, True)], 2, [4, 1, 3]),
    ("bigru_then_gru", [("gru", 3, True, True), ("gru", 2, False)], 3, [6, 3, 1, 4]),
]

specs, results = [], []
for c in CASES:
    s, r = case(*c)
    specs.append(s)
    results.append(r)


def trained(name, cell, units, k, loss, f, lengths):
    """A target at every step: cell(units, returnSequences) then dense(k) per
    step, a loss over the real steps weighted per sequence; the training
    objective nn's fit minimizes, and its gradient."""
    p = make_layer(cell, f, units)
    head = {"W": normal(units, k), "b": normal(k, scale=0.2)}
    xs = [normal(L, f, scale=1.0) for L in lengths]
    sw = rng.uniform(0.5, 2.0, size=len(lengths))
    if loss == "mse":
        ys = [normal(L, k, scale=1.0) for L in lengths]
    else:
        ys = [rng.integers(0, k, size=L).astype(np.float64) for L in lengths]
    lv, run = torch_cell(cell, p, f, units)
    hd = dense_leaves(head)
    num = torch.zeros(())
    den = 0.0
    for x, y, w in zip(xs, ys, sw):
        out = run(torch.tensor(x)[None])[0] @ hd["W"] + hd["b"]  # [L, k]
        if loss == "mse":
            num = num + w * ((out - torch.tensor(y)) ** 2).sum()
            den += w * y.size
        else:
            num = num + w * F.cross_entropy(out, torch.tensor(y.astype(np.int64)), reduction="sum")
            den += w * len(y)
    L = num / den
    L.backward()
    enc = lambda a: {"data": np.asarray(a).ravel().tolist(), "shape": list(np.asarray(a).shape)}
    spec = {"name": name, "features": f, "lengths": lengths, "cell": cell, "units": units, "outputs": k, "loss": loss,
            "x": [x.tolist() for x in xs], "y": [y.tolist() for y in ys], "sampleWeight": sw.tolist(),
            "params": [{k2: enc(v) for k2, v in p.items()}, {k2: enc(v) for k2, v in head.items()}]}
    result = {"name": name, "objective": float(L),
              "grads": [{k2: enc(v.grad.numpy()) for k2, v in lv.items()}, {k2: enc(v.grad.numpy()) for k2, v in hd.items()}]}
    return spec, result


import torch.nn.functional as F  # noqa: E402
TRAINED = [
    ("gru_per_step_mse", "gru", 4, 2, "mse", 3, [5, 2, 4, 1]),
    ("lstm_per_step_cross_entropy", "lstm", 3, 3, "crossEntropy", 2, [4, 6, 2]),
]
trained_specs, trained_results = [], []
for c in TRAINED:
    s, r = trained(*c)
    trained_specs.append(s)
    trained_results.append(r)

meta = {"generator": "rnn_reference.py", "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "dtype": "float64",
        "objective": "L = sum over sequences of sum(weight * output), each sequence run alone"}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "rnn-cases.json"), "w") as f:
    json.dump({"meta": meta, "cases": specs, "trained": trained_specs}, f)
with open(os.path.join(OUT, "rnn-torch.json"), "w") as f:
    json.dump({"meta": meta, "results": results, "trained": trained_results}, f)
print(f"{len(specs)} cases and {len(trained_specs)} trained objectives written")
