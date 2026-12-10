from contextlib import nullcontext
from dataclasses import asdict

import torch
from torch import nn
from torch.nn.utils import parametrize
from torch_weighttracker import WeightTracker
from torch_weighttracker.trackers import TrackerType

from codeq.quantization import activation_bits, layers, retained_fraction, weight_bits, weight_quantizer

NORMS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)


def tracker(model, example_inputs, *, include=()):
    """BOPs and sparsity of the live model; bit-widths are re-read from the quantizers on every track()."""
    t = WeightTracker(
        model,
        example_inputs=example_inputs,
        weight_bitwidth_fn=lambda name, module: weight_bits(module),
        activation_bitwidth_fn=lambda name, module: activation_bits(module),
    )
    t.create_tracker(TrackerType.UNSTRUCTURED_BOPS, include=include, ignore=NORMS, log_total_bops=True, log_layerwise_stats=True)
    t.create_tracker(TrackerType.UNSTRUCTURED_SPARSITY, include=include, ignore=NORMS)
    return t


@torch.no_grad()
def measure(model, t):
    with parametrize.cached():
        out = t.track()
    bops, sparsity = out["unstructured_bops"], out["unstructured_sparsity"]
    per_layer, bit_sum, continuous_bit_sum, numel = {}, 0.0, 0.0, 0
    for name, module in layers(model):
        quantizer = weight_quantizer(module)
        bits = weight_bits(module)
        weight = module.weight if quantizer is None else module.parametrizations.weight.original
        count = weight.numel()
        bit_sum += bits * count
        continuous_bits = float(quantizer.continuous_bits().detach()) if hasattr(quantizer, "continuous_bits") else bits
        continuous_bit_sum += continuous_bits * count
        numel += count
        retained = retained_fraction(quantizer)
        per_layer[name] = {
            "weight_bits": bits,
            "continuous_bits": continuous_bits,
            "act_bits": activation_bits(module),
            "sparsity": float(sparsity["layers"][name]),
            "retained_fraction": float(retained) if retained is not None else None,
        }
    return {
        "bops": 100 * float(bops["bops"]) / float(bops["baseline"]),
        "sparsity": 100 * float(sparsity["sparsity"]),
        "mean_bits": bit_sum / numel,
        "mean_continuous_bits": continuous_bit_sum / numel,
        "layers": per_layer,
    }


class CompressionGradientStats:
    """Sample SGD drives and realized steps in physical compression fractions."""

    def __init__(self, model, optimizer, cfg):
        self.quantizers = [weight_quantizer(module) for _, module in layers(model)]
        self.optimizer = optimizer
        self.groups = {g["name"]: g for g in optimizer.param_groups if g["name"] in ("dz", "bit")}
        self.bit_floor = cfg.min_bits / cfg.max_bits
        self.gradients = {name: [] for name in self.groups}
        self.updates = {name: [] for name in self.groups}
        self.bound_proposals = []

    @torch.no_grad()
    def positions(self):
        return {
            "dz": torch.stack([retained_fraction(q) for q in self.quantizers]),
            "bit": torch.stack([q.theta_bit for q in self.quantizers]),
        }

    def before_step(self):
        positions = self.positions()
        for name, group in self.groups.items():
            params = group["params"]
            with torch.no_grad():
                drive = torch.stack([p.grad + group["weight_decay"] * p if p.grad is not None
                                     else torch.zeros_like(p) for p in params])
                self.gradients[name].append(drive)
                if name == "bit" and self.bit_floor is not None:
                    momentum = torch.stack([
                        self.optimizer.state.get(p, {}).get("momentum_buffer", torch.zeros_like(p))
                        for p in params
                    ])
                    full_drive = drive + group["momentum"] * momentum
                    low = positions[name] <= self.bit_floor
                    high = positions[name] >= 1
                    inward = (low & (drive < 0)) | (high & (drive > 0))
                    blocked = inward & ((low & (full_drive >= 0)) | (high & (full_drive <= 0)))
                    self.bound_proposals.append(torch.stack((inward.sum(), blocked.sum())))
        return {name: position.detach() for name, position in positions.items()}

    @torch.no_grad()
    def after_step(self, before):
        for name, position in self.positions().items():
            self.updates[name].append(position - before[name])

    def summary(self):
        result = {"samples": len(self.gradients["bit"])}
        for name in self.groups:
            samples = torch.stack(self.gradients[name])
            mean = samples.mean(0)
            updates = torch.stack(self.updates[name])
            result[name] = {
                "mean_gradient_norm": float(mean.norm()),
                "rms_gradient_variation": float((samples - mean).square().sum(1).mean().sqrt()),
                "rms_step": float(updates.square().sum(1).mean().sqrt()),
            }
        if self.bound_proposals:
            inward, blocked = torch.stack(self.bound_proposals).sum(0).tolist()
            result.update(inward_bit_proposals=inward, blocked_inward_bit_proposals=blocked)
        return result


def epoch_log(row, optimizer):
    """Small scalar view for W&B; full layer records stay in the local history."""
    out = {key: row[key] for key in ("epoch", "train_loss", "top1", "f1", "exact_match", "eval_loss", "bops", "sparsity") if key in row}
    out.update({key: row[key] for key in ("soft_bops", "resource_penalty") if key in row})
    if "weight_diagnostics" in row:
        diagnostics = row["weight_diagnostics"]
        out.update({f"quantizer/{key}": diagnostics[f"mean_{key}"] for key in (
            "reachable_nonzero_levels", "used_nonzero_levels", "missing_nonzero_levels",
        )})
        for name, scope in (("nnz_mse", "nonzero_weight_error"), ("nnz_in_range_mse", "nonzero_in_range_error")):
            if diagnostics[scope]["mse"] is not None:
                out[f"quantizer/{name}"] = diagnostics[scope]["mse"]
    out.update({f"lr/{group['name']}": group["lr"] for group in optimizer.param_groups})
    for name, value in row.get("compression_gradients", {}).items():
        if isinstance(value, dict):
            out.update({f"compression_gradients/{name}/{key}": scalar for key, scalar in value.items()})
        else:
            out[f"compression_gradients/{name}"] = value
    if any(group["name"] == "bit" for group in optimizer.param_groups):
        out["mean_bits"] = row["mean_bits"]
        if "mean_continuous_bits" in row:
            out["mean_continuous_bits"] = row["mean_continuous_bits"]
    layers = list(row["layers"].values())
    out["quantizer/zero_layers"] = sum(layer["sparsity"] == 1 for layer in layers)
    out.update({key: row[key] for key in ("train_seconds", "evaluation_seconds", "epoch_seconds") if key in row})
    values = [layer["retained_fraction"] for layer in layers if layer["retained_fraction"] is not None]
    if values:
        out.update({"quantizer/retained_fraction/mean": sum(values) / len(values),
                    "quantizer/retained_fraction/min": min(values), "quantizer/retained_fraction/max": max(values)})
    return out


def logging_context(cfg, out, info):
    if not cfg.wandb:
        return nullcontext()
    import wandb

    return wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity or None,
                      id=out.name, resume="allow", group=out.parent.name,
                      name=f"{out.parent.name}/{out.name}",
                      dir=str(out), config=asdict(cfg) | {"run_dir": str(out), "gpu": info["gpu"]},
                      settings=wandb.Settings(x_disable_stats=True, disable_code=True,
                                              disable_git=True, console="off"))
