"""Development-only feasibility pilot; no final test set or author code used."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "topic-a-feasibility-20261025"))
from numerical_preflight import hamiltonian


class Model(nn.Module):
    def __init__(self, n=8, latent=2, width=32, context=0):
        super().__init__()
        self.n, self.latent, self.context = n, latent, context
        if latent:
            self.encoder = nn.Sequential(nn.Linear(n, width), nn.Tanh(),
                                         nn.Linear(width, width), nn.Tanh(),
                                         nn.Linear(width, 2 * latent))
        indices = torch.arange(n)
        delta = indices[:, None] - indices[None, :]
        self.register_buffer("mask", ((delta > 0) & (delta <= context)).float())
        self.w1 = nn.Parameter(torch.randn(n, n + latent, width) / np.sqrt(n + latent))
        self.b1 = nn.Parameter(torch.zeros(n, width))
        self.w2 = nn.Parameter(torch.randn(n, width) / np.sqrt(width))
        self.b2 = nn.Parameter(torch.zeros(n))

    def encode(self, x):
        mean, logvar = self.encoder(2 * x - 1).chunk(2, dim=-1)
        return mean, logvar.clamp(-8, 6)

    def decode(self, x, z):
        prefix = (2 * x[:, None, :] - 1) * self.mask[None, :, :]
        inputs = torch.cat((prefix, z[:, None, :].expand(-1, self.n, -1)), dim=-1)
        hidden = torch.tanh(torch.einsum("bni,niw->bnw", inputs, self.w1) + self.b1)
        return torch.einsum("bnw,nw->bn", hidden, self.w2) + self.b2

    def terms(self, x):
        if self.latent:
            mean, logvar = self.encode(x)
            z = mean + torch.exp(logvar / 2) * torch.randn_like(mean)
            kl = (-0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(-1)).mean()
        else:
            z, kl = x.new_zeros((len(x), 0)), x.new_zeros(())
        recon = F.binary_cross_entropy_with_logits(self.decode(x, z), x, reduction="none").sum(-1).mean()
        return recon, kl

    def counts(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = int((self.n * self.n - self.mask.sum().item()) * self.w1.shape[-1])
        return {"allocated": total, "effective": total - inactive}


def build_data(seed, shots=256):
    rng = np.random.default_rng(seed)
    parameters, probabilities, samples, targets, gaps = [], [], [], [], []
    for j2 in np.linspace(0, .8, 7):
        for h in np.linspace(.6, 1.6, 7):
            matrix, spins = hamiltonian(8, -1, float(j2), float(h))
            energy, state = np.linalg.eigh(matrix)
            p = state[:, 0] ** 2
            gap = energy[1] - energy[0]
            assert gap > 1e-8 and np.linalg.norm(matrix @ state[:, 0] - energy[0] * state[:, 0]) < 1e-10
            np.testing.assert_allclose(p.sum(), 1, atol=1e-12)
            observables = np.stack([(spins * np.roll(spins, -1, axis=1)).mean(1),
                                    (spins * np.roll(spins, -2, axis=1)).mean(1),
                                    spins.mean(1) ** 2], axis=1)
            bits = ((1 - spins) / 2).astype(np.float32)
            samples.append(bits[rng.choice(len(p), shots, p=p)])
            targets.append(p @ observables)
            probabilities.append(p)
            parameters.append([float(j2), float(h)])
            gaps.append(float(gap))
    order = rng.permutation(len(parameters))
    splits = {"train": order[:35], "validation": order[35:42], "development_holdout": order[42:]}
    assert len(set().union(*(set(v) for v in splits.values()))) == 49
    return {"parameters": np.array(parameters), "p": np.array(probabilities),
            "samples": np.array(samples), "targets": np.array(targets), "bits": bits,
            "observables": observables, "splits": splits, "gaps": gaps}


@torch.no_grad()
def evaluate_elbo(model, x, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        recon, kl = model.terms(x)
    return {"negative_elbo": float(recon + kl), "reconstruction_nll": float(recon), "kl": float(kl)}


@torch.no_grad()
def marginal(model, bits, order):
    """Enumerate binary outcomes, integrate the 2D Gaussian prior by quadrature."""
    if model.latent:
        assert model.latent == 2
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        z = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2) * np.sqrt(2)
        weights = np.outer(weights, weights).ravel() / np.pi
    else:
        z, weights = np.empty((1, 0)), np.ones(1)
    x = torch.from_numpy(bits)
    output = np.zeros(len(bits), dtype=np.float64)
    for start in range(0, len(z), 32):
        zs = torch.tensor(z[start:start + 32], dtype=torch.float32)
        tiled_x = x.repeat(len(zs), 1)
        tiled_z = zs.repeat_interleave(len(x), dim=0)
        logits = model.decode(tiled_x, tiled_z)
        logp = -F.binary_cross_entropy_with_logits(logits, tiled_x, reduction="none").sum(-1)
        p = logp.reshape(len(zs), len(x)).double().exp().numpy()
        output += weights[start:start + len(zs)] @ p
    assert abs(output.sum() - 1) < 2e-5 and np.all(output > 0)
    return output


def distribution_scores(p, q):
    positive = p > 0
    return {"cross_entropy_nats": float(-np.sum(p * np.log(q))),
            "kl_data_to_model_nats": float(np.sum(p[positive] * np.log(p[positive] / q[positive]))),
            "total_variation": float(.5 * np.abs(p - q).sum()),
            "normalization": float(q.sum())}


def fit_probe(features, data):
    train, val, hold = (data["splits"][key] for key in ["train", "validation", "development_holdout"])
    center, scale = features[train].mean(0), features[train].std(0)
    scale = np.maximum(scale, 1e-8)
    x = np.column_stack((np.ones(len(features)), (features - center) / scale))
    y = data["targets"]
    ys = np.maximum(y[train].std(0), 1e-8)
    candidates = []
    for alpha in [.001, .01, .1, 1., 10.]:
        penalty = np.eye(x.shape[1]) * alpha
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(x[train].T @ x[train] + penalty, x[train].T @ y[train])
        predictions = x @ coefficients
        score = np.mean(((predictions[val] - y[val]) / ys) ** 2)
        candidates.append((score, alpha, predictions))
    _, alpha, predicted = min(candidates, key=lambda item: item[0])
    return {"ridge_alpha": alpha, "development_rmse_C1_C2_m2": np.sqrt(np.mean((predicted[hold] - y[hold]) ** 2, 0)).tolist()}


@torch.no_grad()
def latent_scores(model, data, seed):
    shape = data["samples"].shape
    x = torch.from_numpy(data["samples"].reshape(-1, shape[-1]))
    mu, logvar = model.encode(x)
    point_mu = mu.numpy().reshape(shape[0], shape[1], -1)
    features = np.concatenate((point_mu.mean(1), (point_mu ** 2).mean(1)), axis=1)
    probe = fit_probe(features, data)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        z = mu + torch.exp(logvar / 2) * torch.randn_like(mu)
        base = model.decode(x, z)
        shuffled = model.decode(x, z[torch.randperm(len(z))])
    hold = data["splits"]["development_holdout"]
    nll_change = (F.binary_cross_entropy_with_logits(shuffled, x, reduction="none")
                  - F.binary_cross_entropy_with_logits(base, x, reduction="none")).sum(-1)
    probe["shuffle_latent_nll_change_nats"] = float(nll_change.reshape(shape[0], shape[1])[hold].mean())
    probe["shuffle_probability_change"] = float((base.sigmoid() - shuffled.sigmoid()).abs().reshape(shape)[hold].mean())
    probe["holdout_kl_nats"] = float((-.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1)).reshape(shape[0], shape[1])[hold].mean())
    return probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--output", default="run-01")
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    data = build_data(args.seed)
    train_x = torch.from_numpy(data["samples"][data["splits"]["train"]].reshape(-1, 8))
    val_x = torch.from_numpy(data["samples"][data["splits"]["validation"]].reshape(-1, 8))
    rng = np.random.default_rng(args.seed + 1)
    train_p = data["p"][data["splits"]["train"]].mean(0)
    iid_x = torch.from_numpy(data["bits"][rng.choice(256, 2048, p=train_p)])
    report = {"scope": "Development feasibility pilot, not final testing or a multi-seed conclusion",
              "seed": args.seed, "epochs": args.epochs, "shots_per_point": 256,
              "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "numpy": np.__version__, "torch": torch.__version__, "device": "cpu", "threads": 1,
              "parameter_grid": data["parameters"].tolist(), "minimum_gap": min(data["gaps"]),
              "splits": {k: v.tolist() for k, v in data["splits"].items()},
              "models": {}, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "physics_source_sha256": hashlib.sha256((ROOT.parent / "topic-a-feasibility-20261025" / "numerical_preflight.py").read_bytes()).hexdigest(),
              "samples_sha256": hashlib.sha256(data["samples"].tobytes()).hexdigest()}
    direct = (1 - 2 * data["samples"])
    direct_features = np.stack([(direct * np.roll(direct, -1, axis=2)).mean((1, 2)),
                                (direct * np.roll(direct, -2, axis=2)).mean((1, 2)),
                                (direct.mean(2) ** 2).mean(1)], -1)
    hold = data["splits"]["development_holdout"]
    report["direct_estimator_rmse_C1_C2_m2"] = np.sqrt(np.mean((direct_features[hold] - data["targets"][hold]) ** 2, 0)).tolist()
    train_centered = train_x.numpy() - train_x.numpy().mean(0)
    _, _, axes = np.linalg.svd(train_centered, full_matrices=False)
    pcs = (data["samples"] - train_x.numpy().mean(0)) @ axes[:2].T
    report["pca_probe"] = fit_probe(np.concatenate((pcs.mean(1), (pcs ** 2).mean(1)), 1), data)
    torch.manual_seed(args.seed)
    report["random_encoder"] = latent_scores(Model(context=0), data, args.seed + 3)
    for name, context, latent in [("factorized", 0, 2), ("short_ar", 2, 2),
                                  ("full_ar", 7, 2), ("no_latent_ar", 7, 0)]:
        torch.manual_seed(args.seed)
        model = Model(context=context, latent=latent)
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        permutation_rng = torch.Generator().manual_seed(args.seed)
        initial = evaluate_elbo(model, val_x, args.seed + 2)
        history = []
        train_start = time.perf_counter()
        for epoch in range(args.epochs):
            beta = min(1., (epoch + 1) / 10)
            order = torch.randperm(len(train_x), generator=permutation_rng)
            totals = np.zeros(3)
            for batch in order.split(256):
                recon, kl = model.terms(train_x[batch])
                loss = recon + beta * kl
                assert torch.isfinite(loss)
                optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                optimizer.step()
                totals += [float(recon.detach()), float(kl.detach()), float(norm)]
            record = {"epoch": epoch + 1, "beta": beta, "train_mean_recon_kl_gradnorm": (totals / 35).tolist(),
                      "validation": evaluate_elbo(model, val_x, args.seed + 2)}
            history.append(record)
            if (epoch + 1) % 20 == 0:
                print(name, "epoch", epoch + 1, "val", record["validation"], flush=True)
        train_seconds = time.perf_counter() - train_start
        q12, q20 = marginal(model, data["bits"], 12), marginal(model, data["bits"], 20)
        scores12, scores20 = distribution_scores(train_p, q12), distribution_scores(train_p, q20)
        metrics = {"parameters": model.counts(), "initial_validation": initial,
                   "final_validation": history[-1]["validation"], "iid_elbo": evaluate_elbo(model, iid_x, args.seed + 2),
                   "training_seconds": train_seconds, "seconds_per_epoch": train_seconds / args.epochs,
                   "mixture_marginal_20pt_quadrature": scores20,
                   "quadrature_CE_12_vs_20_difference": abs(scores12["cross_entropy_nats"] - scores20["cross_entropy_nats"]),
                   "history": history}
        if latent:
            metrics["latent"] = latent_scores(model, data, args.seed + 3)
        torch.save(model.state_dict(), output / (name + ".pt"))
        report["models"][name] = metrics
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, "finished", {k: v for k, v in metrics.items() if k != "history"}, flush=True)
    report["wall_seconds"] = time.perf_counter() - start
    report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TOTAL_SECONDS", report["wall_seconds"], "PEAK_RSS_BYTES", report["process_peak_rss_bytes"])


if __name__ == "__main__":
    main()
