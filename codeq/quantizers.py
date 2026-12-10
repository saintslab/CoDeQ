"""Weight and activation quantizers and functional quantization operators."""

import math

import torch
from torch import nn

from codeq.quantization import AdjacentBitGradient, ClampSTE, ReluSTE, RoundSTE, p99


def uniform_quantize(w, bits, scale_from):
    levels = 2 ** (bits - 1) - 1
    step = (scale_from / levels).clamp(min=torch.finfo(w.dtype).eps)
    return ClampSTE.apply(RoundSTE.apply(w / step), -levels, levels) * step


class DeadZoneQuantizer(nn.Module):
    """CoDeQ with directly optimized retained-span and precision coordinates."""

    def __init__(self, bits=4, learn_bits=False, min_bits=2, max_bits=8,
                 init_theta_dz=0.995, init_theta_bit=0.995, bit_backward="ste", *, device=None, dtype=None):
        super().__init__()
        self.theta_dz = nn.Parameter(torch.tensor(float(init_theta_dz), device=device, dtype=dtype))
        if learn_bits:
            self.theta_bit = nn.Parameter(torch.tensor(float(init_theta_bit), device=device, dtype=dtype))
        self.learn_bits = learn_bits
        self.fixed_bits = float(bits)
        self.min_bits = float(min_bits)
        self.max_bits = float(max_bits)
        self.bit_backward = bit_backward

    def continuous_bits(self):
        return self.max_bits * self.theta_bit if self.learn_bits else self.theta_dz.new_tensor(self.fixed_bits)

    def bits(self):
        value = self.continuous_bits()
        return RoundSTE.apply(value) if self.learn_bits else value

    def statistic(self, weight):
        return p99(weight)

    def forward(self, weight):
        radius = self.statistic(weight)
        deadzone = 2 * radius * (1 - self.theta_dz)
        return self._quantize(weight, radius, deadzone)

    def _quantize(self, weight, radius, deadzone):
        if self.bit_backward == "ste" or not self.learn_bits or not torch.is_grad_enabled():
            return self._on_grid(weight, radius, deadzone, self.bits())
        beta = self.continuous_bits()
        bits = beta.detach().round()
        output = self._on_grid(weight, radius, deadzone, bits)
        with torch.no_grad():
            lower = beta.floor().clamp(self.min_bits, self.max_bits - 1)
            direction = (bits == lower).to(bits) * 2 - 1
            alternate = self._on_grid(weight, radius, deadzone, bits + direction)
            difference = direction * (alternate - output)
        return AdjacentBitGradient.apply(output, beta, difference)

    def _on_grid(self, weight, radius, deadzone, bits):
        levels = 2 ** (bits - 1) - 1
        step = (radius - deadzone / 2) / (levels - 0.5) + 1e-8
        shift = deadzone / 2 - step / 2
        compressed = weight.sign() * ReluSTE.apply(weight.abs() - shift)
        codes = ClampSTE.apply(RoundSTE.apply(compressed / step), -levels, levels)
        return step * codes + shift * codes.sign()


class PruneUniformQuantizer(nn.Module):
    """Fixed-bit pruning plus uniform quantization, with sigmoid mask feedback."""

    learn_bits = False

    def __init__(self, bits=4, init_theta_dz=0.995, *, temperature=20.0, device=None, dtype=None):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.theta_dz = nn.Parameter(torch.tensor(float(init_theta_dz), device=device, dtype=dtype))
        self.fixed_bits = float(bits)
        self.temperature = float(temperature)

    def bits(self):
        return self.theta_dz.new_tensor(self.fixed_bits)

    def continuous_bits(self):
        return self.bits()

    def statistic(self, weight):
        return p99(weight)

    def forward(self, weight, *, radius=None, threshold=None):
        radius = self.statistic(weight) if radius is None else radius
        threshold = radius * (1 - self.theta_dz) if threshold is None else threshold
        bits = self.bits()
        margin = weight.abs() - threshold
        keep = margin > 0
        if not torch.is_grad_enabled():
            return uniform_quantize(weight.masked_fill(~keep, 0), bits, radius)
        width = (radius / self.temperature).clamp_min(torch.finfo(weight.dtype).eps)
        soft = torch.sigmoid(margin / width)
        mask = keep.to(weight.dtype) + (soft - soft.detach())
        return mask * uniform_quantize(weight, bits, radius)


class ActivationQuantizer(nn.Module):
    """Dynamic per-tensor asymmetric affine fake quantization; the range always contains 0."""

    def __init__(self, bits):
        super().__init__()
        self.bits = bits

    def forward(self, x):
        qmax = 2**self.bits - 1
        with torch.no_grad():
            lo = x.detach().amin().clamp(max=0)
            hi = x.detach().amax().clamp(min=0)
            scale = ((hi - lo) / qmax).clamp(min=torch.finfo(x.dtype).eps)
            zero_point = torch.round(-lo / scale).clamp(0, qmax)
        q = ClampSTE.apply(RoundSTE.apply(x / scale + zero_point), 0, qmax)
        return (q - zero_point) * scale


class LSQActivationQuantizer(nn.Module):
    """Per-tensor LSQ with first-batch initialization and a fixed integer range.

    ``signed=None`` selects signed/unsigned codes once from the initialization
    batch. Scale gradients use 1/sqrt(N * qmax), with N features per example.
    """

    def __init__(self, bits, signed=None):
        super().__init__()
        if not 2 <= bits <= 16:
            raise ValueError("LSQ activation bits must be 2–16")
        self.bits = bits
        self.signed = signed
        self.scale = nn.Parameter(torch.ones(()))
        self.register_buffer("qmin", torch.tensor(float(-2 ** (bits - 1) if signed is not False else 0)))
        self.register_buffer("qmax", torch.tensor(float(2 ** (bits - 1) - 1 if signed is not False else 2**bits - 1)))
        self.register_buffer("initialized", torch.tensor(False))
        # Avoid reading a CUDA buffer (and synchronizing) on every forward.
        self._initialized = False

    @torch.no_grad()
    def initialize(self, x):
        if self._initialized:
            return
        if x.numel() == 0 or not bool(torch.isfinite(x).all()):
            raise ValueError("LSQ initialization requires nonempty, finite activations")
        # An all-zero batch gives no evidence of unsigned data; retain signed
        # codes and a usable fallback scale if this site becomes active later.
        signed = self.signed
        if signed is None:
            signed = bool(x.amin() < 0) or not bool(x.amax() > 0)
        self.qmin.fill_(-2 ** (self.bits - 1) if signed else 0)
        self.qmax.fill_(2 ** (self.bits - 1) - 1 if signed else 2**self.bits - 1)
        mean_abs = x.detach().to(self.scale.dtype).abs().mean()
        initial = 2 * mean_abs / self.qmax.sqrt()
        self.scale.copy_(torch.where(mean_abs > 0, initial, torch.ones_like(initial)))
        self.initialized.fill_(True)
        self._initialized = True

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._initialized = bool(self.initialized)

    def forward(self, x):
        if not self._initialized:
            if torch.jit.is_tracing():
                raise RuntimeError("Initialize LSQ activations before tracing")
            self.initialize(x)
        step = self.scale.abs().clamp(min=torch.finfo(self.scale.dtype).eps)
        features = x[0].numel() if x.ndim > 1 else x.numel()
        factor = (self.qmax * features).clamp(min=1).rsqrt()
        step = step.detach() + (step - step.detach()) * factor
        # Native clipping supplies LSQ's saturation gradients; only round uses
        # an STE. In particular, clipped inputs still train the learned scale.
        codes = RoundSTE.apply(torch.clamp(x / step, min=self.qmin, max=self.qmax))
        return codes * step
