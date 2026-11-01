"""Small snapshot VAE/AR models for development and implementation validation.

The site-specific tanh decoder and explicit prefix mask are adapted from this
project's historical ``work/topic-a-pilot-20261025/pilot.py``. They are not an
implementation copied from the cited papers' authors. Splitting encoder and
decoder widths permits later capacity controls without changing the encoder.

Inputs are binary Z-basis snapshots only. Physical parameters, exact
probabilities and targets are intentionally absent from the model interface.
"""
from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class SnapshotModel(nn.Module):
    """Bernoulli snapshot model with a Gaussian latent and bounded prefix.

    ``context=k`` permits site i to use sites max(0, i-k), ..., i-1. This is
    a linear generation order, with no wraparound despite the physical chain's
    periodic boundary conditions. ``latent_dim=0`` removes the encoder and
    latent inputs entirely. Each output site has its own one-hidden-layer MLP.

    Sampling methods accept a torch.Generator for an independent RNG stream;
    omitting it uses PyTorch's default stream. No method resets a random seed.
    Parameter initialization follows the standard PyTorch default RNG stream.
    """

    def __init__(self, n: int = 8, latent_dim: int = 2,
                 encoder_width: int = 32, decoder_width: int = 32,
                 context: int = 0):
        super().__init__()
        self.n = _integer(n, "n", 1)
        self.latent_dim = _integer(latent_dim, "latent_dim", 0)
        self.encoder_width = _integer(encoder_width, "encoder_width", 1)
        self.decoder_width = _integer(decoder_width, "decoder_width", 1)
        self.context = _integer(context, "context", 0)
        if self.context >= self.n:
            raise ValueError("context must be less than n")

        if self.latent_dim:
            self.encoder = nn.Sequential(
                nn.Linear(self.n, self.encoder_width), nn.Tanh(),
                nn.Linear(self.encoder_width, self.encoder_width), nn.Tanh(),
                nn.Linear(self.encoder_width, 2 * self.latent_dim),
            )

        indices = torch.arange(self.n)
        distance = indices[:, None] - indices[None, :]
        self.register_buffer("mask", ((distance > 0)
                                     & (distance <= self.context)).to(torch.get_default_dtype()))
        self.w1 = nn.Parameter(
            torch.randn(self.n, self.n + self.latent_dim, self.decoder_width)
            / math.sqrt(self.n + self.latent_dim)
        )
        self.b1 = nn.Parameter(torch.zeros(self.n, self.decoder_width))
        self.w2 = nn.Parameter(torch.randn(self.n, self.decoder_width)
                               / math.sqrt(self.decoder_width))
        self.b2 = nn.Parameter(torch.zeros(self.n))

    def _validate_tensor(self, tensor: torch.Tensor, name: str,
                         columns: int, batch_size: int | None = None) -> None:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise ValueError(f"{name} must be a floating-point torch.Tensor")
        if tensor.ndim != 2 or tensor.shape[1] != columns or tensor.shape[0] < 1:
            raise ValueError(f"{name} must have shape [nonempty batch, {columns}]")
        if batch_size is not None and tensor.shape[0] != batch_size:
            raise ValueError(f"{name} must have batch size {batch_size}")
        if tensor.dtype != self.w1.dtype or tensor.device != self.w1.device:
            raise ValueError(f"{name} must have the model's dtype and device")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must contain only finite values")

    def _validate_samples(self, x: torch.Tensor, *, binary: bool) -> None:
        self._validate_tensor(x, "x", self.n)
        if binary and not bool(((x == 0) | (x == 1)).all()):
            raise ValueError("x must contain only binary values 0 and 1")

    @staticmethod
    def _validate_options(generator: torch.Generator | None = None,
                          disable_latent: bool = False) -> None:
        if generator is not None and not isinstance(generator, torch.Generator):
            raise ValueError("generator must be a torch.Generator or None")
        if not isinstance(disable_latent, bool):
            raise ValueError("disable_latent must be a bool")

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior mean and log-variance, clamped to [-8, 6].

        For a model without latent variables both outputs have shape [B, 0].
        """
        self._validate_samples(x, binary=True)
        if not self.latent_dim:
            return x.new_zeros((len(x), 0)), x.new_zeros((len(x), 0))
        mean, logvar = self.encoder(2 * x - 1).chunk(2, dim=-1)
        return mean, logvar.clamp(-8, 6)

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor, *,
                       generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw one posterior latent per row; empty latents consume no RNG."""
        self._validate_options(generator)
        self._validate_tensor(mean, "mean", self.latent_dim)
        self._validate_tensor(logvar, "logvar", self.latent_dim, len(mean))
        if not self.latent_dim:
            return mean
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device,
                            generator=generator)
        return mean + torch.exp(logvar / 2) * noise

    def decode(self, x: torch.Tensor, z: torch.Tensor, *,
               disable_latent: bool = False) -> torch.Tensor:
        """Return [B, n] logits using only the permitted prefix and supplied z.

        Continuous finite x is accepted for derivative tests. Training and
        log-probability entrypoints require binary snapshots. ``disable_latent``
        sets every latent input to zero, severing all decoder dependence on z;
        this diagnostic is not a separately trained model without a latent.
        """
        self._validate_options(disable_latent=disable_latent)
        self._validate_samples(x, binary=False)
        self._validate_tensor(z, "z", self.latent_dim, len(x))
        if disable_latent:
            z = torch.zeros_like(z)
        prefix = (2 * x[:, None, :] - 1) * self.mask[None, :, :]
        inputs = torch.cat((prefix, z[:, None, :].expand(-1, self.n, -1)), dim=-1)
        hidden = torch.tanh(torch.einsum("bni,niw->bnw", inputs, self.w1) + self.b1)
        return torch.einsum("bnw,nw->bn", hidden, self.w2) + self.b2

    def terms(self, x: torch.Tensor, *, generator: torch.Generator | None = None,
              disable_latent: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean reconstruction NLL and posterior-to-prior KL, in nats.

        Sum over all sites (NLL) or latent dimensions (KL), then average over
        the batch. VAE reconstruction uses one posterior draw per snapshot;
        it is not the marginal likelihood after integrating over the prior.
        A training script must explicitly choose any KL weight. Disabling
        latent decoder inputs leaves the encoder's KL term intact.
        """
        self._validate_options(generator, disable_latent)
        self._validate_samples(x, binary=True)
        if self.latent_dim:
            mean, logvar = self.encode(x)
            z = self.reparameterize(mean, logvar, generator=generator)
            kl = (-0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(-1)).mean()
        else:
            z = x.new_zeros((len(x), 0))
            kl = x.new_zeros(())
        logits = self.decode(x, z, disable_latent=disable_latent)
        reconstruction = F.binary_cross_entropy_with_logits(
            logits, x, reduction="none"
        ).sum(-1).mean()
        return reconstruction, kl

    def conditional_log_prob(self, x: torch.Tensor, z: torch.Tensor, *,
                             disable_latent: bool = False) -> torch.Tensor:
        """Return log p(x|z) per snapshot; no integration over latent variables.

        The factorized/AR product is evaluated using each row's actual prefix.
        For latent_dim=0 this is the unconditional AR log-probability.
        """
        self._validate_samples(x, binary=True)
        logits = self.decode(x, z, disable_latent=disable_latent)
        return -F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(-1)

    @torch.no_grad()
    def generate(self, num_samples: int, *, generator: torch.Generator | None = None,
                 z: torch.Tensor | None = None,
                 disable_latent: bool = False) -> torch.Tensor:
        """Generate binary rows sequentially, holding each row's z fixed.

        Without supplied z, draw it once from the standard Gaussian prior.
        The encoder is never used. Supplied z must have num_samples rows and
        the model's dtype/device, including shape [num_samples, 0] for AR.
        """
        num_samples = _integer(num_samples, "num_samples", 1)
        self._validate_options(generator, disable_latent)
        if z is None:
            z = torch.randn((num_samples, self.latent_dim), dtype=self.w1.dtype,
                            device=self.w1.device, generator=generator)
        else:
            self._validate_tensor(z, "z", self.latent_dim, num_samples)
        x = self.w1.new_zeros((num_samples, self.n))
        for site in range(self.n):
            logits = self.decode(x, z, disable_latent=disable_latent)
            x[:, site] = torch.bernoulli(logits[:, site].sigmoid(), generator=generator)
        return x

    def parameter_counts(self) -> dict[str, int]:
        """Report allocated scalars and scalars connected by the prefix mask.

        Permanently masked snapshot-input weights remain allocated, but do not
        enter the effective count. This structural count is not a statement of
        statistical degrees of freedom or learned latent usage. Transient
        ``disable_latent`` diagnostics do not alter the reported model counts.
        """
        encoder = sum(p.numel() for p in self.encoder.parameters()) if self.latent_dim else 0
        allocated = sum(p.numel() for p in self.parameters())
        decoder = allocated - encoder
        inactive = (self.n * self.n - int(self.mask.sum().item())) * self.decoder_width
        return {
            "allocated": allocated,
            "effective": allocated - inactive,
            "encoder_allocated": encoder,
            "encoder_effective": encoder,
            "decoder_allocated": decoder,
            "decoder_effective": decoder - inactive,
        }
