"""CPU model-invariant checks; synthetic inputs only, no formal experiment data."""
from __future__ import annotations

import copy
import io
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantum_latent.models import SnapshotModel


CONFIGURATIONS = ((0, 2), (2, 2), (7, 2), (7, 0))


def bit_strings(n):
    """Enumerate in the project's site-0-as-least-significant-bit order."""
    return ((torch.arange(2**n)[:, None] >> torch.arange(n)) & 1).float()


def generator(seed):
    return torch.Generator().manual_seed(seed)


def positive_decoder(model):
    """A nonsaturated fixture makes every permitted connection observable."""
    with torch.no_grad():
        model.w1.fill_(0.15)
        model.b1.fill_(0.1)
        model.w2.fill_(0.15)
        model.b2.zero_()
    return model


@torch.no_grad()
def sequential_reference(model, z, rng):
    """Independent sampling loop with one supplied z per complete snapshot."""
    result = z.new_zeros((len(z), model.n))
    for site in range(model.n):
        probability = model.decode(result, z)[:, site].sigmoid()
        result[:, site] = torch.bernoulli(probability, generator=rng)
    return result


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.bits = bit_strings(8)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(183)

    def test_only_permitted_prefix_bits_can_change_each_logit(self):
        for context, latent_dim in CONFIGURATIONS:
            model = positive_decoder(SnapshotModel(context=context, latent_dim=latent_dim))
            x = self.bits[:16]
            z = x.new_full((len(x), latent_dim), 0.3)
            reference = model.decode(x, z)
            for site in range(8):
                for changed_site in range(8):
                    with self.subTest(context=context, latent_dim=latent_dim,
                                      site=site, changed_site=changed_site):
                        changed = x.clone()
                        changed[:, changed_site] = 1 - changed[:, changed_site]
                        output = model.decode(changed, z)[:, site]
                        if 0 < site - changed_site <= context:
                            self.assertGreater(float((output - reference[:, site]).abs().max().detach()), 1e-5)
                        else:
                            torch.testing.assert_close(output, reference[:, site], atol=0, rtol=0)
            # The physical chain is periodic; the autoregressive ordering is not.
            self.assertEqual(float(model.mask[0, -1]), 0.0)

    def test_input_and_parameter_gradients_obey_the_prefix_mask(self):
        for context, latent_dim in CONFIGURATIONS:
            model = positive_decoder(SnapshotModel(context=context, latent_dim=latent_dim))
            x = self.bits[:3].clone().requires_grad_()
            z = x.new_full((len(x), latent_dim), 0.2)
            for site in range(8):
                gradient, = torch.autograd.grad(model.decode(x, z)[:, site].sum(), x)
                for input_site in range(8):
                    with self.subTest(context=context, latent_dim=latent_dim,
                                      site=site, input_site=input_site):
                        if 0 < site - input_site <= context:
                            self.assertTrue(torch.all(gradient[:, input_site] > 0))
                        else:
                            self.assertEqual(int(torch.count_nonzero(gradient[:, input_site])), 0)
            model.decode(x, z).sum().backward()
            blocked = (model.mask == 0).unsqueeze(-1).expand(-1, -1, model.decoder_width)
            self.assertEqual(int(torch.count_nonzero(model.w1.grad[:, :8][blocked])), 0)

    def test_fixed_latent_joint_probabilities_normalize_over_all_256_states(self):
        for context, latent_dim in CONFIGURATIONS:
            model = SnapshotModel(context=context, latent_dim=latent_dim).double()
            x = self.bits.double()
            # A single shared z defines p(x|z); posterior z(x) is not used here.
            for value in ([0.0, 0.0], [0.7, -0.4]):
                z = x.new_tensor(value[:latent_dim]).expand(len(x), -1)
                with self.subTest(context=context, latent_dim=latent_dim, z=value):
                    log_probability = model.conditional_log_prob(x, z)
                    self.assertEqual(log_probability.shape, (256,))
                    probability = model.decode(x, z).sigmoid()
                    independent_product = torch.where(x.bool(), probability, 1 - probability).prod(-1)
                    torch.testing.assert_close(log_probability.exp(), independent_product,
                                               atol=1e-14, rtol=1e-12)
                    self.assertAlmostEqual(float(log_probability.exp().sum().detach()), 1.0, places=12)

    def test_loss_matches_hand_calculated_bernoulli_nll_and_gaussian_kl(self):
        model = SnapshotModel(n=3, context=2).double()
        x = torch.tensor([[0., 1., 1.], [1., 0., 1.]], dtype=torch.float64)
        probabilities = torch.tensor([[0.2, 0.5, 0.8], [0.6, 0.3, 0.4]], dtype=x.dtype)
        means = x.new_tensor([[0.2, -0.5], [0.7, 0.1]])
        variances = x.new_tensor([[0.5, 2.0], [1.5, 0.8]])
        expected_recon = -sum(math.log(float(probabilities[b, i]) if x[b, i]
                                       else 1 - float(probabilities[b, i]))
                              for b in range(2) for i in range(3)) / 2
        expected_kl = sum((float(variances[b, j]) + float(means[b, j]) ** 2 - 1
                           - math.log(float(variances[b, j]))) / 2
                          for b in range(2) for j in range(2)) / 2
        with patch.object(model, "encode", return_value=(means, variances.log())), \
                patch.object(model, "decode", return_value=torch.logit(probabilities)):
            recon, kl = model.terms(x, generator=generator(101))
        self.assertEqual(recon.ndim, 0)
        self.assertEqual(kl.ndim, 0)
        self.assertAlmostEqual(float(recon), expected_recon, places=12)
        self.assertAlmostEqual(float(kl), expected_kl, places=12)

    def test_reparameterization_value_and_pathwise_gradients(self):
        model = SnapshotModel()
        mean = torch.tensor([[0.2, -0.4], [0.7, 0.1]], requires_grad=True)
        logvar = torch.tensor([[0.3, -0.5], [0.1, 0.8]], requires_grad=True)
        epsilon = torch.randn(mean.shape, generator=generator(99))
        z = model.reparameterize(mean, logvar, generator=generator(99))
        torch.testing.assert_close(z, mean + (logvar / 2).exp() * epsilon, atol=0, rtol=0)
        gradient_mean, gradient_logvar = torch.autograd.grad(z.sum(), (mean, logvar))
        torch.testing.assert_close(gradient_mean, torch.ones_like(mean), atol=0, rtol=0)
        torch.testing.assert_close(gradient_logvar, 0.5 * (logvar / 2).exp() * epsilon)

    def test_reconstruction_gradient_reaches_encoder_through_sampled_z(self):
        for context in (0, 2, 7):
            model = SnapshotModel(context=context)
            reconstruction, _ = model.terms(self.bits[:32], generator=generator(119))
            reconstruction.backward()
            gradients = [p.grad for p in model.encoder.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 1e-6)

    def test_disabled_latent_breaks_reconstruction_path_but_keeps_kl(self):
        model = positive_decoder(SnapshotModel(context=7))
        x = self.bits[:8]
        z = torch.full((len(x), 2), 0.4, requires_grad=True)
        self.assertGreater(float((model.decode(x, z) - model.decode(x, -z)).abs().max().detach()), 0.01)
        disabled = model.decode(x, z, disable_latent=True)
        torch.testing.assert_close(disabled, model.decode(x, -z, disable_latent=True), atol=0, rtol=0)
        gradient, = torch.autograd.grad(disabled.sum(), z, allow_unused=True)
        self.assertTrue(gradient is None or torch.count_nonzero(gradient) == 0)
        reconstruction, kl = model.terms(x, generator=generator(5), disable_latent=True)
        encoder = tuple(model.encoder.parameters())
        gradients = torch.autograd.grad(reconstruction, encoder, allow_unused=True, retain_graph=True)
        self.assertTrue(all(g is None or torch.count_nonzero(g) == 0 for g in gradients))
        kl_gradients = torch.autograd.grad(kl, encoder)
        self.assertGreater(sum(float(g.abs().sum()) for g in kl_gradients), 1e-6)

    def test_no_latent_model_has_no_encoder_parameters_and_zero_kl(self):
        model = SnapshotModel(context=7, latent_dim=0)
        x = self.bits[:8]
        mean, logvar = model.encode(x)
        self.assertEqual(mean.shape, (len(x), 0))
        self.assertEqual(logvar.shape, (len(x), 0))
        self.assertFalse(any(name.startswith("encoder.") for name, _ in model.named_parameters()))
        reconstruction, kl = model.terms(x, generator=generator(6))
        self.assertEqual(float(kl), 0.0)
        torch.testing.assert_close(reconstruction, -model.conditional_log_prob(x, mean).mean())
        self.assertEqual(model.parameter_counts()["encoder_allocated"], 0)

    def test_generation_matches_independent_sequential_sampler_without_encoding(self):
        for context, latent_dim in CONFIGURATIONS:
            model = SnapshotModel(context=context, latent_dim=latent_dim)
            z = torch.randn((64, latent_dim), generator=generator(32))
            expected = sequential_reference(model, z, generator(33))
            with patch.object(model, "encode", side_effect=AssertionError("generation must not encode")):
                actual = model.generate(64, z=z, generator=generator(33))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertFalse(actual.requires_grad)
            self.assertTrue(torch.all((actual == 0) | (actual == 1)))

    def test_unconditional_generation_draws_one_prior_z_per_snapshot(self):
        model = SnapshotModel(context=2)
        rng = generator(18)
        z = torch.randn((48, 2), generator=rng)
        expected = sequential_reference(model, z, rng)
        actual = model.generate(48, generator=generator(18))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_generated_frequencies_match_nonuniform_small_joint_distribution(self):
        model = positive_decoder(SnapshotModel(n=3, context=2, latent_dim=0, decoder_width=8))
        with torch.no_grad():
            model.b2.copy_(torch.tensor([-0.9, 0.6, -0.3]))
            bits = bit_strings(3)
            exact = model.conditional_log_prob(bits, torch.empty((8, 0))).exp()
            self.assertGreater(float((exact - 1 / 8).abs().max()), 0.04)
            shots = 16000
            samples = model.generate(shots, generator=generator(203))
            indices = (samples.long() * (2 ** torch.arange(3))).sum(-1)
            frequency = torch.bincount(indices, minlength=8) / shots
            # Prespecified six-standard-error tolerance plus a 0.2% floor.
            tolerance = 6 * torch.sqrt(exact * (1 - exact) / shots) + 0.002
            self.assertTrue(torch.all((frequency - exact).abs() <= tolerance))

    def test_short_optimization_has_finite_gradients_and_reproduces_with_same_seed(self):
        for context, latent_dim in CONFIGURATIONS:
            initial = SnapshotModel(context=context, latent_dim=latent_dim)
            outcomes = []
            for _ in range(2):
                model = copy.deepcopy(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
                rng = generator(311)
                losses = []
                for _ in range(3):
                    recon, kl = model.terms(self.bits[:64], generator=rng)
                    loss = recon + kl
                    self.assertTrue(torch.isfinite(loss))
                    self.assertGreaterEqual(float(kl.detach()), -1e-6)
                    optimizer.zero_grad()
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))
                    optimizer.step()
                    losses.append(float(loss.detach()))
                outcomes.append((copy.deepcopy(model.state_dict()), losses))
            self.assertEqual(outcomes[0][1], outcomes[1][1])
            for key, value in outcomes[0][0].items():
                torch.testing.assert_close(value, outcomes[1][0][key], atol=0, rtol=0)
            self.assertTrue(any(not torch.equal(initial.state_dict()[key], value)
                                for key, value in outcomes[0][0].items()))

    def test_state_dict_round_trip_preserves_predictions_and_generation(self):
        for context, latent_dim in CONFIGURATIONS:
            model = SnapshotModel(context=context, latent_dim=latent_dim)
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            stream.seek(0)
            restored = SnapshotModel(context=context, latent_dim=latent_dim)
            restored.load_state_dict(torch.load(stream, weights_only=True))
            x = self.bits[:16]
            z = torch.randn((len(x), latent_dim), generator=generator(1))
            torch.testing.assert_close(model.decode(x, z), restored.decode(x, z), atol=0, rtol=0)
            torch.testing.assert_close(model.generate(16, generator=generator(2)),
                                       restored.generate(16, generator=generator(2)), atol=0, rtol=0)

    def test_explicit_generator_avoids_global_rng_side_effects_and_dependencies(self):
        model = SnapshotModel(context=2)
        x = self.bits[:16]
        mean, logvar = model.encode(x)
        before = torch.get_rng_state().clone()
        first_z = model.reparameterize(mean, logvar, generator=generator(87))
        first_terms = model.terms(x, generator=generator(88))
        first_samples = model.generate(16, generator=generator(89))
        torch.testing.assert_close(torch.get_rng_state(), before, atol=0, rtol=0)
        torch.manual_seed(98765)
        torch.rand(25)
        torch.testing.assert_close(first_z, model.reparameterize(mean, logvar, generator=generator(87)), atol=0, rtol=0)
        for first, again in zip(first_terms, model.terms(x, generator=generator(88))):
            torch.testing.assert_close(first, again, atol=0, rtol=0)
        torch.testing.assert_close(first_samples, model.generate(16, generator=generator(89)), atol=0, rtol=0)

    def test_parameter_counts_distinguish_allocated_and_mask_effective_capacity(self):
        counts = []
        for context, latent_dim in CONFIGURATIONS:
            model = SnapshotModel(context=context, latent_dim=latent_dim)
            count = model.parameter_counts()
            self.assertEqual(set(count), {"allocated", "effective", "encoder_allocated",
                                          "encoder_effective", "decoder_allocated", "decoder_effective"})
            self.assertTrue(all(type(value) is int for value in count.values()))
            self.assertEqual(count["allocated"], sum(p.numel() for p in model.parameters()))
            encoder = sum(p.numel() for name, p in model.named_parameters() if name.startswith("encoder."))
            self.assertEqual(count["encoder_allocated"], encoder)
            self.assertEqual(count["encoder_effective"], encoder)
            allowed_edges = sum(min(site, context) for site in range(8))
            inactive = (8 * 8 - allowed_edges) * model.decoder_width
            self.assertEqual(count["effective"], count["allocated"] - inactive)
            self.assertEqual(count["decoder_effective"], count["decoder_allocated"] - inactive)
            self.assertEqual(count["decoder_allocated"] + encoder, count["allocated"])
            counts.append(count)
        self.assertEqual(len({count["allocated"] for count in counts[:3]}), 1)
        self.assertLess(counts[0]["effective"], counts[1]["effective"])
        self.assertLess(counts[1]["effective"], counts[2]["effective"])

    def test_invalid_configuration_is_rejected(self):
        for change in ({"n": 0}, {"n": True}, {"n": 8.0}, {"latent_dim": -1},
                       {"latent_dim": False}, {"latent_dim": 2.0}, {"encoder_width": 0},
                       {"decoder_width": 0}, {"context": -1}, {"context": 8},
                       {"context": True}, {"context": 2.0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                SnapshotModel(**change)

    def test_invalid_samples_latents_and_generation_arguments_are_rejected(self):
        model = SnapshotModel()
        x = self.bits[:4]
        z = torch.zeros((4, 2))
        for bad in (x.long(), x.double(), x[:, :7], x[0], x[:0],
                    torch.full_like(x, 0.5), torch.full_like(x, float("nan")),
                    {"samples": x, "targets": torch.zeros(4)}):
            for operation in (model.encode, model.terms):
                with self.subTest(operation=operation.__name__, bad_type=type(bad)), self.assertRaises(ValueError):
                    operation(bad)
        for bad_z in (z[:, :1], z[:3], z.double(), z.long(),
                      torch.full_like(z, float("inf")), [[0.0, 0.0]] * 4):
            with self.subTest(bad_z_type=type(bad_z)), self.assertRaises(ValueError):
                model.decode(x, bad_z)
        with self.assertRaises(ValueError):
            model.conditional_log_prob(torch.full_like(x, 0.5), z)
        with self.assertRaises(ValueError):
            model.decode(torch.full_like(x, float("nan")), z)
        with self.assertRaises(TypeError):
            model.terms(x, targets=torch.zeros(4))
        for count in (0, -1, True, 2.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                model.generate(count)
        with self.assertRaises(ValueError):
            model.generate(5, z=z)


if __name__ == "__main__":
    unittest.main()
