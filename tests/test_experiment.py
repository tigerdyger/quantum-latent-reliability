"""Development-only checks of epoch execution, persistence and data boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from quantum_latent.experiment import beta_at_epoch, initialize_model, train_epochs, training_seeds


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.model_config = {"n": 4, "latent_dim": 2, "encoder_width": 5,
                             "decoder_width": 6, "context": 2}
        self.config = {"batch_size": 7, "validation_every": 1}
        bits = torch.arange(16)
        self.samples = ((bits[:, None] >> torch.arange(4)) & 1).float()
        self.validation = self.samples[::3].clone()
        self.seeds = training_seeds(41)

    def run_training(self, name, **kwargs):
        settings = {"model_config": self.model_config, "training_config": self.config,
                    "seeds": self.seeds, "output_dir": self.folder / name,
                    "until_epoch": 2, "data_id": "synthetic-development-only",
                    "checkpoint_epochs": (1, 2)}
        settings.update(kwargs)
        return train_epochs(self.samples, self.validation, **settings)

    def state(self, name):
        return torch.load(self.folder / name / "latest.pt", weights_only=True)

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (tuple, list)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(first, second)

    def test_two_epochs_equal_one_plus_resume_for_all_training_state(self):
        continuous = self.run_training("continuous")
        self.run_training("resume", until_epoch=1)
        resumed = self.run_training("resume", resume=True)
        self.assertEqual(continuous["history"], resumed["history"])
        self.assert_nested_equal(self.state("continuous"), self.state("resume"))
        self.assertEqual([row["snapshots"] for row in resumed["history"]], [16, 16])
        self.assertEqual([row["batches"] for row in resumed["history"]], [3, 3])
        self.assertEqual(sorted(p.name for p in (self.folder / "resume").glob("epoch-*.pt")),
                         ["epoch-000001.pt", "epoch-000002.pt"])

    def test_validation_frequency_cannot_change_training_weights_or_streams(self):
        self.run_training("every", training_config={**self.config, "validation_every": 1})
        self.run_training("rare", training_config={**self.config, "validation_every": 10})
        first, second = self.state("every"), self.state("rare")
        self.assert_nested_equal(first["model_state"], second["model_state"])
        self.assert_nested_equal(first["optimizer_state"], second["optimizer_state"])
        for name in ("batch", "posterior"):
            self.assertTrue(torch.equal(first["rng_states"][name], second["rng_states"][name]))
        self.assertFalse(torch.equal(first["rng_states"]["evaluation"], second["rng_states"]["evaluation"]))

    def test_global_rng_runtime_and_source_samples_are_unchanged(self):
        rng = torch.random.get_rng_state().clone()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        before = self.samples.clone()
        self.run_training("isolation")
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(before, self.samples))
        self.assertEqual(threads, torch.get_num_threads())
        self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())

    def test_same_seed_encoders_pair_across_context_and_decoder_width(self):
        first = initialize_model(self.model_config, 41)
        second = initialize_model({**self.model_config, "context": 0, "decoder_width": 11}, 41)
        self.assert_nested_equal(first.encoder.state_dict(), second.encoder.state_dict())
        third = initialize_model(self.model_config, 42)
        self.assertFalse(torch.equal(first.encoder[0].weight, third.encoder[0].weight))
        self.assertEqual(self.seeds, {"initialization": 41, "batch": 1041,
                                    "posterior": 2041, "evaluation": 3041})

    def test_warmup_beta_and_validation_elbo_are_explicit(self):
        result = self.run_training("warmup", training_config={**self.config, "beta_schedule": "warmup10"})
        self.assertEqual([row["beta"] for row in result["history"]], [0.1, 0.2])
        for row in result["history"]:
            self.assertAlmostEqual(row["loss_nats_per_snapshot"],
                                   row["reconstruction_nll_nats_per_snapshot"]
                                   + row["beta"] * row["kl_rate_nats_per_snapshot"], places=6)
            validation = row["validation"]
            self.assertEqual(validation["negative_elbo_nats_per_snapshot"],
                             validation["reconstruction_nll_nats_per_snapshot"]
                             + validation["kl_rate_nats_per_snapshot"])
        self.assertEqual(beta_at_epoch(10, "warmup10"), 1.0)
        self.assertEqual(beta_at_epoch(400, "warmup10"), 1.0)
        self.assertEqual(beta_at_epoch(1, "constant"), 1.0)

    def test_only_samples_are_accepted_for_training_and_validation(self):
        with self.assertRaisesRegex(ValueError, "samples must"):
            train_epochs({"samples": self.samples, "targets": object()}, self.validation,
                         model_config=self.model_config, training_config=self.config,
                         seeds=self.seeds, output_dir=self.folder / "bad", until_epoch=1, data_id="x")
        with self.assertRaises(TypeError):
            self.run_training("bad-targets", targets=torch.zeros(1))
        self.run_training("a", data_id="metadata-one")
        self.run_training("b", data_id="metadata-two")
        self.assert_nested_equal(self.state("a")["model_state"], self.state("b")["model_state"])

    def test_resume_rejects_config_id_samples_and_source_contract_changes(self):
        self.run_training("contract", until_epoch=1, source_hashes={"extra.py": "a" * 64})
        original = (self.folder / "contract" / "latest.pt").read_bytes()
        variants = [{"data_id": "changed"}, {"seeds": training_seeds(42)},
                    {"training_config": {**self.config, "learning_rate": 0.001}},
                    {"model_config": {**self.model_config, "context": 1}},
                    {"source_hashes": {"extra.py": "b" * 64}}]
        for kwargs in variants:
            base = {"source_hashes": {"extra.py": "a" * 64}, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "contract mismatch"):
                self.run_training("contract", resume=True, **base)
        self.samples[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            self.run_training("contract", resume=True, source_hashes={"extra.py": "a" * 64})
        self.assertEqual(original, (self.folder / "contract" / "latest.pt").read_bytes())
        attempts = [json.loads(p.read_text()) for p in (self.folder / "contract").glob("attempt-*.json")]
        self.assertEqual(sum(row["status"] == "failed" for row in attempts), 6)

    def test_new_run_refuses_existing_directory_and_resume_is_explicit(self):
        self.run_training("exists", until_epoch=1)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_training("exists")
        with self.assertRaisesRegex(ValueError, "existing real"):
            self.run_training("absent", resume=True)
        self.run_training("exists", resume=True)
        with self.assertRaisesRegex(ValueError, "precedes"):
            self.run_training("exists", resume=True, until_epoch=1)

    def test_failure_retains_last_boundary_and_can_resume_without_losing_failure(self):
        import quantum_latent.experiment as experiment
        real_epoch = experiment._epoch

        def fail_second(*args, **kwargs):
            if args[4] == 2:
                raise RuntimeError("injected epoch two failure")
            return real_epoch(*args, **kwargs)

        with patch("quantum_latent.experiment._epoch", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.run_training("failed")
        self.assertEqual(self.state("failed")["epoch"], 1)
        failures = [p for p in (self.folder / "failed").glob("attempt-*.json")
                    if json.loads(p.read_text())["status"] == "failed"]
        self.assertEqual(len(failures), 1)
        failure_bytes = failures[0].read_bytes()
        self.run_training("failed", resume=True)
        self.run_training("continuous")
        self.assert_nested_equal(self.state("failed"), self.state("continuous"))
        self.assertEqual(failure_bytes, failures[0].read_bytes())

    def test_inconsistent_log_or_missing_milestone_requires_explicit_repair(self):
        self.run_training("log", until_epoch=1)
        (self.folder / "log" / "history.json").write_text("[]\n")
        with self.assertRaisesRegex(ValueError, "inconsistent epoch log"):
            self.run_training("log", resume=True)
        self.assertEqual((self.folder / "log" / "history.json").read_text(), "[]\n")
        self.run_training("milestone", until_epoch=1)
        (self.folder / "milestone" / "epoch-000001.pt").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete milestone"):
            self.run_training("milestone", resume=True)

    def test_nonfinite_optimizer_failure_and_ar_zero_kl_are_recorded(self):
        with patch("torch.optim.Adam.step", side_effect=RuntimeError("optimizer failed")):
            with self.assertRaisesRegex(RuntimeError, "optimizer failed"):
                self.run_training("optimizer-failed")
        self.assertEqual(self.state("optimizer-failed")["epoch"], 0)
        result = self.run_training("ar", model_config={**self.model_config, "latent_dim": 0, "context": 3})
        self.assertTrue(all(row["kl_rate_nats_per_snapshot"] == 0 for row in result["history"]))

    def test_invalid_options_rejected_before_run_creation(self):
        options = [{"training_config": {"targets": "forbidden"}},
                   {"training_config": {"learning_rate": float("nan")}},
                   {"training_config": {"beta_schedule": "best"}},
                   {"training_config": {"batch_size": False}},
                   {"seeds": {**self.seeds, "batch": 41}},
                   {"model_config": {**self.model_config, "target": 3}},
                   {"checkpoint_epochs": (2, 1)}, {"resume": "yes"},
                   {"source_hashes": {"file": "bad"}}]
        for i, kwargs in enumerate(options):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_training(f"bad-{i}", **kwargs)
            self.assertFalse((self.folder / f"bad-{i}").exists())


if __name__ == "__main__":
    unittest.main()
