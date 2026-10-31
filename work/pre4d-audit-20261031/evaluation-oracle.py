"""Independent synthetic prior-integral oracle; no training or physical data.

From the repository root:
  .venv/bin/python work/pre4d-audit-20261031/evaluation-oracle.py --output /new/path.json
The optional output path must not already exist. Without it, print JSON only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantum_latent.evaluation import distribution_metrics, marginal_distribution
from quantum_latent.models import SnapshotModel


def check():
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(183)
            model = SnapshotModel(n=4, latent_dim=2, context=3,
                                  encoder_width=3, decoder_width=2).double()
        with torch.no_grad():
            model.w1.copy_(torch.tensor(np.sin(np.arange(model.w1.numel()))
                                       .reshape(model.w1.shape) * .35))
            model.b1.copy_(torch.tensor([[.1, -.2], [.2, .3], [-.1, .4], [.25, -.15]],
                                       dtype=torch.float64))
            model.w2.copy_(torch.tensor([[1.1, -.3], [-.5, .7], [.8, -.4], [.3, 1.2]],
                                       dtype=torch.float64))
            model.b2.copy_(torch.tensor([.1, -.2, .3, -.4], dtype=torch.float64))
        axis = np.linspace(-8., 8., 321)
        z0, z1 = np.meshgrid(axis, axis, indexing="ij")
        nodes = np.stack([z0, z1], axis=-1)
        density = np.exp(-.5 * (z0 * z0 + z1 * z1)) / (2 * np.pi)
        w1, b1, w2, b2 = [getattr(model, name).detach().numpy()
                          for name in ("w1", "b1", "w2", "b2")]
        oracle = []
        # Independent NumPy formula: no model.decode/conditional_log_prob,
        # GH nodes/weights, or project's basis/observable helpers are used.
        for integer in range(16):
            bits = np.array([(integer >> site) & 1 for site in range(4)])
            joint = np.ones_like(z0)
            for site in range(4):
                inputs = np.zeros(nodes.shape[:-1] + (6,))
                inputs[..., :site] = 2 * bits[:site] - 1
                inputs[..., 4:] = nodes
                logits = np.tanh(inputs @ w1[site] + b1[site]) @ w2[site] + b2[site]
                bernoulli = 1 / (1 + np.exp(-logits))
                joint *= bernoulli if bits[site] else 1 - bernoulli
            oracle.append(np.trapezoid(np.trapezoid(density * joint, axis, axis=1), axis, axis=0))
        actual = np.exp(marginal_distribution(model, order=40, chunk_size=127))
        error = float(np.max(np.abs(actual - oracle)))
        assert error < 1e-10, error
        invalid_cases = []
        p, log_q = np.full(16, 1 / 16), np.full(16, -np.log(16))
        for name, original in (("exact_probabilities", p), ("log_q", log_q)):
            for dtype in (complex, str, object):
                value = original.astype(dtype)
                if dtype is complex:
                    value += .01j
                try:
                    distribution_metrics(value if name == "exact_probabilities" else p,
                                         value if name == "log_q" else log_q)
                except ValueError as exc:
                    invalid_cases.append({"input": name, "dtype": dtype.__name__,
                                          "rejected": True, "error": str(exc)})
                else:
                    raise AssertionError(f"{name} accepted {dtype.__name__}")
        files = [Path(__file__), ROOT / "quantum_latent/evaluation.py", ROOT / "quantum_latent/models.py"]
        return {
            "purpose": "independent synthetic evaluation oracle and invalid-input regression",
            "status": "passed", "training_steps": 0, "physical_points_solved": 0,
            "final_test_used": False,
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "threads": 1, "device": "cpu"},
            "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in files},
            "integral": {"n": 4, "latent_dim": 2, "context": 3,
                         "dtype": "float64", "gh_order": 40, "gh_pair_chunk": 127,
                         "dense_axis": {"lower": -8., "upper": 8., "nodes": 321},
                         "gh_probabilities": actual.tolist(), "dense_probabilities": oracle,
                         "maximum_absolute_error": error, "acceptance_tolerance": 1e-10,
                         "gh_total_probability": float(actual.sum()),
                         "dense_total_probability": float(np.sum(oracle)),
                         "scope": "one fixed synthetic decoder; not a general GH error bound"},
            "invalid_input_regressions": invalid_cases,
        }
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = check()
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if arguments.output:
        with arguments.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(payload, end="")
