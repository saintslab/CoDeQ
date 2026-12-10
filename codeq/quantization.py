"""Quantization primitives and model integration helpers."""

import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class ClampSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lo, hi):
        return torch.clamp(x, min=lo, max=hi)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


class ReluSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad):
        return grad


class AdjacentBitGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, beta, difference):
        ctx.save_for_backward(difference)
        return output

    @staticmethod
    def backward(ctx, grad):
        (difference,) = ctx.saved_tensors
        return grad, (grad * difference).sum(), None


def upper_tail_values(x, low, count):
    """Exact upper-tail selection, ported from codeq-github/src/quantizer.py."""
    tail = x.topk(x.numel() - low, sorted=False).values
    return tail.topk(count, largest=False, sorted=True).values


def quantile(x, q):
    x = x.reshape(-1)
    position = q * (x.numel() - 1)
    low = math.floor(position)
    # Preserve kthvalue's gradient/tie behavior; CoDeQ's range is detached.
    if (x.is_cuda and x.numel() >= 65536 and x.numel() - low <= x.numel() // 16
            and not (torch.is_grad_enabled() and x.requires_grad)):
        values = upper_tail_values(x, low, 1 if position == low else 2)
        return values[0] if position == low else values[0].lerp(values[1], position - low)
    lower = torch.kthvalue(x, low + 1).values
    if position == low:
        return lower
    upper = torch.kthvalue(x, low + 2).values
    return lower.lerp(upper, position - low)


def p99(w):
    with torch.no_grad():
        return quantile(w.detach().abs(), 0.99)


def layers(model):
    return [(name, m) for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def weight_quantizer(module):
    if parametrize.is_parametrized(module, "weight"):
        return module.parametrizations.weight[0]
    return None


def weight_bits(module):
    quantizer = weight_quantizer(module)
    return 32 if quantizer is None else int(quantizer.bits().item())


def activation_bits(module):
    quantizer = getattr(module, "act_quant", None)
    return 32 if quantizer is None else quantizer.bits


def retained_fraction(quantizer):
    from codeq.quantizers import DeadZoneQuantizer, PruneUniformQuantizer

    return quantizer.theta_dz if isinstance(quantizer, (DeadZoneQuantizer, PruneUniformQuantizer)) else None


def make_weight_quantizer(cfg, initial_weight):
    from codeq.quantizers import DeadZoneQuantizer, PruneUniformQuantizer

    if cfg.method != "codeq":
        raise ValueError(f"No weight quantizer for method {cfg.method!r}")
    factory = {"device": initial_weight.device, "dtype": initial_weight.dtype}
    if cfg.quantizer_variant == "magnitude_uniform_sigmoid":
        if cfg.learn_bits:
            raise ValueError("Prune + uniform requires fixed bits")
        quantizer = PruneUniformQuantizer(
            bits=cfg.w_bits, init_theta_dz=cfg.init_theta_dz,
            temperature=cfg.prune_uniform_temperature, **factory,
        )
    elif cfg.quantizer_variant == "deadzone_clamped":
        quantizer = DeadZoneQuantizer(
            bits=cfg.w_bits, learn_bits=cfg.learn_bits, min_bits=cfg.min_bits, max_bits=cfg.max_bits,
            init_theta_dz=cfg.init_theta_dz, init_theta_bit=cfg.init_theta_bit, bit_backward=cfg.bit_backward,
            **factory,
        )
    else:
        raise ValueError(f"Unknown quantizer variant {cfg.quantizer_variant!r}")
    return quantizer


def quantize_activations(module, args):
    return (module.act_quant(args[0]), *args[1:])


def attach(model, cfg):
    from codeq.quantizers import ActivationQuantizer, LSQActivationQuantizer

    for i, (_, module) in enumerate(layers(model)):
        if cfg.method != "dense":
            quantizer = make_weight_quantizer(cfg, module.weight)
            parametrize.register_parametrization(module, "weight", quantizer)
        bits = cfg.input_act_bits if i == 0 else cfg.act_bits
        if bits < 32:
            if cfg.act_quantizer == "lsq":
                signed = {"auto": None, "signed": True, "unsigned": False}[cfg.act_signed]
                module.act_quant = LSQActivationQuantizer(bits, signed).to(module.weight)
            else:
                module.act_quant = ActivationQuantizer(bits)
            module.register_forward_pre_hook(quantize_activations)


@torch.no_grad()
def initialize_activations(model, example_inputs):
    """Initialize LSQ on training data without updating normalization statistics."""
    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        model(example_inputs)
    finally:
        for module, training in modes.items():
            module.training = training


def param_groups(model, cfg):
    from codeq.quantizers import LSQActivationQuantizer

    groups = {"decay": [], "no_decay": [], "dz": [], "bit": [], "act": []}
    activation_scales = {id(module.scale) for module in model.modules() if isinstance(module, LSQActivationQuantizer)}
    excluded = model.no_weight_decay() if hasattr(model, "no_weight_decay") else set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in activation_scales:
            groups["act"].append(p)
        elif name.endswith("theta_dz"):
            groups["dz"].append(p)
        elif name.endswith("theta_bit"):
            groups["bit"].append(p)
        elif not cfg.decay_norm_bias and (p.ndim <= 1 or name.endswith(".bias") or name in excluded or "relative_position_bias_table" in name):
            groups["no_decay"].append(p)
        else:
            groups["decay"].append(p)
    settings = {
        "decay": (cfg.lr, cfg.weight_decay),
        "no_decay": (cfg.lr, 0.0),
        "dz": (cfg.dz_lr, cfg.dz_weight_decay),
        "bit": (cfg.bit_lr, 0.0),
        "act": (cfg.lr, 0.0),
    }
    return [
        {"name": name, "params": params, "lr": settings[name][0], "weight_decay": settings[name][1]}
        for name, params in groups.items()
        if params
    ]


@torch.no_grad()
def project_thetas(optimizer, *_, min_theta_bit):
    for group in optimizer.param_groups:
        if group["name"] in ("dz", "bit"):
            lower = min_theta_bit if group["name"] == "bit" else 0.
            for parameter in group["params"]:
                parameter.clamp_(lower, 1.)


def sanity_check(cfg):
    """Deterministic CPU preflight before a training run."""
    if cfg.method == "dense":
        return
    weight = torch.cat((torch.linspace(-1, 1, 257), torch.tensor([-10., 10.]))).requires_grad_()
    quantizer = make_weight_quantizer(cfg, weight)
    output = quantizer(weight)
    (output * torch.linspace(-0.7, 1.3, len(weight))).sum().backward()
    tensors = [output, weight.grad, *(p.grad for p in quantizer.parameters() if p.requires_grad)]
    if any(t is None or not torch.isfinite(t).all() for t in tensors):
        raise ValueError(f"Nonfinite or missing forward/backward values in {cfg.quantizer_variant}")
    quantizer.eval()
    with torch.no_grad():
        if not torch.equal(output, quantizer(weight)):
            raise ValueError(f"Training/evaluation forward mismatch in {cfg.quantizer_variant}")
