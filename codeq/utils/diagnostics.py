"""Final-weight reconstruction and codebook diagnostics; never changes training."""
from statistics import mean

import torch

from codeq import quantization
from codeq.quantizers import DeadZoneQuantizer, PruneUniformQuantizer


def reconstruction_error(weight, reconstructed, mask):
    weight, reconstructed = weight[mask].double(), reconstructed[mask].double()
    return {
        "count": weight.numel(),
        "squared_error": float((reconstructed - weight).square().sum()),
        "squared_weight": float(weight.square().sum()),
    }


def summarize_error(error):
    return {
        **error,
        "mse": error["squared_error"] / error["count"] if error["count"] else None,
        "normalized_mse": error["squared_error"] / error["squared_weight"] if error["squared_weight"] else None,
    }


@torch.no_grad()
def reachable_values(quantizer, radius, threshold, bits):
    """Enumerate cells at fixed geometry, including ties and clipped input tails.

    Run the real hard forward operator on centers, boundaries and neighboring
    representable inputs. This distinguishes unreachable levels from reachable
    levels unoccupied by the current weights, including numerical collapse.
    """
    levels = 2 ** (bits - 1) - 1
    if isinstance(quantizer, PruneUniformQuantizer):
        step = (radius / levels).clamp_min(torch.finfo(radius.dtype).eps)
        shift = torch.zeros_like(radius)
    else:
        step = (radius - threshold) / (levels - 0.5) + 1e-8
        shift = threshold - step / 2
    codes = torch.arange(levels + 2, device=radius.device, dtype=radius.dtype)
    anchors = torch.cat((radius.reshape(1), threshold.reshape(1),
                         shift + step * codes, shift + step * (codes + 0.5))).clamp_min(0)
    below = torch.nextafter(anchors, torch.full_like(anchors, -torch.inf)).clamp_min(0)
    above = torch.nextafter(anchors, torch.full_like(anchors, torch.inf))
    magnitudes = torch.cat((below, anchors, above))
    probes = torch.cat((magnitudes, -magnitudes))
    if isinstance(quantizer, PruneUniformQuantizer):
        output = quantizer(probes, radius=radius, threshold=threshold)
    else:
        output = quantizer._on_grid(probes, radius, 2 * threshold, quantizer.bits())
    return output[output != 0].unique()


@torch.no_grad()
def weight_diagnostics(model):
    """Errors pool squared error and counts across weights. Level counts are
    unweighted layer means. NNZ means actual nonzero quantized outputs; in-range
    NNZ excludes range outliers. No activation data or RNG is consumed.
    """
    layers = {}
    scopes = ("all_weight_error", "retained_in_range_error", "nonzero_weight_error", "nonzero_in_range_error")
    for name, module in quantization.layers(model):
        q = quantization.weight_quantizer(module)
        if not isinstance(q, (DeadZoneQuantizer, PruneUniformQuantizer)) or q.learn_bits:
            raise ValueError("Diagnostics require fixed-bit CoDeQ or prune + uniform weight quantizers")
        weight = module.parametrizations.weight.original.detach()
        reconstructed = module.weight.detach()
        radius = q.statistic(weight)
        threshold = radius * (1 - q.theta_dz)
        retained, in_range = weight.abs() > threshold, weight.abs() <= radius
        nonzero = reconstructed != 0
        masks = (torch.ones_like(nonzero), retained & in_range, nonzero, nonzero & in_range)
        values, counts = reconstructed.unique(return_counts=True)
        used = values[values != 0]
        bits = quantization.weight_bits(module)
        reachable = reachable_values(q, radius, threshold, bits)
        if not torch.isin(used, reachable).all():
            raise ValueError(f"Reachability probes missed an observed reconstruction in {name}")
        capacity = 2 ** bits - 2
        layers[name] = {
            "weight_bits": bits, "radius": float(radius),
            "threshold_fraction": float(1 - q.theta_dz),
            "weight_count": weight.numel(), "zero_count": int((~nonzero).sum()),
            "threshold_zero_count": int((~retained).sum()),
            "extra_zero_count": int((retained & ~nonzero).sum()),
            "available_nonzero_levels": capacity,
            "available_magnitude_levels": capacity // 2,
            "reachable_nonzero_levels": reachable.numel(),
            "reachable_magnitude_levels": reachable.abs().unique().numel(),
            "used_nonzero_levels": used.numel(),
            "used_magnitude_levels": used.abs().unique().numel(),
            "missing_nonzero_levels": capacity - reachable.numel(),
            "unoccupied_reachable_nonzero_levels": reachable.numel() - used.numel(),
            "level_values": values.tolist(), "level_counts": counts.tolist(),
            **{scope: summarize_error(reconstruction_error(weight, reconstructed, mask))
               for scope, mask in zip(scopes, masks)},
        }
    if not layers:
        raise ValueError("No quantized Conv/Linear layers to diagnose")
    count = sum(layer["weight_count"] for layer in layers.values())
    totals = {scope: summarize_error({
        key: sum(layer[scope][key] for layer in layers.values())
        for key in ("count", "squared_error", "squared_weight")
    }) for scope in scopes}
    return {
        "sparsity_pct": 100 * sum(layer["zero_count"] for layer in layers.values()) / count,
        "threshold_sparsity_pct": 100 * sum(layer["threshold_zero_count"] for layer in layers.values()) / count,
        "extra_zero_pct": 100 * sum(layer["extra_zero_count"] for layer in layers.values()) / count,
        **{f"mean_{key}": mean(layer[key] for layer in layers.values()) for key in (
            "available_nonzero_levels", "reachable_nonzero_levels", "used_nonzero_levels",
            "available_magnitude_levels", "reachable_magnitude_levels", "used_magnitude_levels",
            "missing_nonzero_levels", "unoccupied_reachable_nonzero_levels",
        )},
        **totals, "layers": layers,
    }
