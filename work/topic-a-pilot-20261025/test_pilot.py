import copy
import unittest

import numpy as np
import torch

from pilot import Model, build_data, marginal


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.bits = torch.tensor(((np.arange(256)[:, None] >> np.arange(8)) & 1), dtype=torch.float32)

    def test_decoder_context_and_normalization(self):
        for context in [0, 2, 7]:
            torch.manual_seed(17)
            model = Model(context=context)
            x, z = self.bits[:16], torch.randn(16, 2)
            reference = model.decode(x, z)
            for site in range(8):
                for altered in range(8):
                    if not (0 < site - altered <= context):
                        changed = x.clone()
                        changed[:, altered] = 1 - changed[:, altered]
                        torch.testing.assert_close(model.decode(changed, z)[:, site], reference[:, site], atol=0, rtol=0)
            for fixed_z in [torch.zeros(1, 2), torch.tensor([[.7, -.4]])]:
                x = self.bits
                logits = model.decode(x, fixed_z.expand(len(x), -1))
                p = (-torch.nn.functional.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(-1)).exp()
                self.assertAlmostEqual(float(p.sum().detach()), 1, places=5)

    def test_loss_gradient_and_deterministic_steps(self):
        torch.manual_seed(9)
        original = Model(context=2)
        outcomes = []
        for _ in range(2):
            model = copy.deepcopy(original)
            torch.manual_seed(10)
            opt = torch.optim.Adam(model.parameters(), lr=.002)
            for _ in range(2):
                recon, kl = model.terms(self.bits[:32])
                self.assertGreaterEqual(float(kl.detach()), -1e-6)
                opt.zero_grad()
                (recon + kl).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                opt.step()
            outcomes.append(model.state_dict())
        for key in outcomes[0]:
            torch.testing.assert_close(outcomes[0][key], outcomes[1][key], atol=0, rtol=0)

    def test_quadrature_no_latent_and_parameter_counts(self):
        torch.manual_seed(7)
        for latent in [0, 2]:
            model = Model(latent=latent, context=7)
            p = marginal(model, self.bits.numpy(), 8)
            self.assertAlmostEqual(float(p.sum()), 1, places=5)
        counts = [Model(context=k).counts() for k in [0, 2, 7]]
        self.assertEqual(len({c["allocated"] for c in counts}), 1)
        self.assertTrue(counts[0]["effective"] < counts[1]["effective"] < counts[2]["effective"])

    def test_latent_sensitivity_detects_disabled_connection(self):
        torch.manual_seed(11)
        model = Model(context=7)
        x, z = self.bits[:32], torch.randn(32, 2)
        with torch.no_grad():
            before = (model.decode(x, z) - model.decode(x, -z)).abs().max()
            self.assertGreater(float(before), .01)
            model.w1[:, model.n:, :] = 0
            torch.testing.assert_close(model.decode(x, z), model.decode(x, -z), atol=0, rtol=0)

    def test_physics_splits_and_reproducible_samples(self):
        data = build_data(20261025)
        again = build_data(20261025)
        np.testing.assert_array_equal(data["samples"], again["samples"])
        self.assertEqual(data["samples"].shape, (49, 256, 8))
        splits = list(data["splits"].values())
        self.assertFalse(set(splits[0]) & set(splits[1]))
        self.assertFalse(set(splits[0]) & set(splits[2]))
        self.assertFalse(set(splits[1]) & set(splits[2]))
        np.testing.assert_allclose(data["p"].sum(1), 1, atol=1e-12)
        self.assertGreater(min(data["gaps"]), 1e-8)


if __name__ == "__main__":
    unittest.main()
