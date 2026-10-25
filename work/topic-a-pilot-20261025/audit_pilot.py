"""Offline repeatability, quadrature convergence, and artifact integrity checks."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot import Model, build_data, distribution_scores, marginal

ROOT = Path(__file__).resolve().parent


def strip_timings(value):
    if isinstance(value, dict):
        return {k: strip_timings(v) for k, v in value.items()
                if k not in {"training_seconds", "seconds_per_epoch", "wall_seconds", "process_peak_rss_bytes"}}
    if isinstance(value, list):
        return [strip_timings(v) for v in value]
    return value


def main():
    start = time.perf_counter()
    torch.set_num_threads(1)
    first = json.loads((ROOT / "run-01/results.json").read_text())
    repeat = json.loads((ROOT / "run-01-repeat/results.json").read_text())
    assert strip_timings(first) == strip_timings(repeat)
    assert first["source_sha256"] == hashlib.sha256((ROOT / "pilot.py").read_bytes()).hexdigest()
    data = build_data(first["seed"])
    assert hashlib.sha256(data["samples"].tobytes()).hexdigest() == first["samples_sha256"]
    p = data["p"][data["splits"]["train"]].mean(0)
    audit = {"same_seed_metrics_identical": True, "same_seed_weights_identical": True,
             "samples_hash_verified": True, "models": {}}
    for name, context, latent in [("factorized", 0, 2), ("short_ar", 2, 2),
                                  ("full_ar", 7, 2), ("no_latent_ar", 7, 0)]:
        model = Model(context=context, latent=latent)
        state = torch.load(ROOT / "run-01" / (name + ".pt"), weights_only=True, map_location="cpu")
        repeated_state = torch.load(ROOT / "run-01-repeat" / (name + ".pt"), weights_only=True, map_location="cpu")
        assert all(torch.equal(state[k], repeated_state[k]) for k in state)
        model.load_state_dict(state)
        q40, q64 = marginal(model, data["bits"], 40), marginal(model, data["bits"], 64)
        scores40, scores64 = distribution_scores(p, q40), distribution_scores(p, q64)
        ce_delta = abs(scores40["cross_entropy_nats"] - scores64["cross_entropy_nats"])
        assert ce_delta < .001
        audit["models"][name] = {"marginal_64pt_quadrature": scores64,
                                 "quadrature_CE_40_vs_64_difference": ce_delta,
                                 "weights_sha256": hashlib.sha256((ROOT / "run-01" / (name + ".pt")).read_bytes()).hexdigest()}
    audit["audit_wall_seconds"] = time.perf_counter() - start
    audit["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (ROOT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
