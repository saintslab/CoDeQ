import fcntl
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from codeq import data, models, quantization
from codeq.utils import metrics
from codeq.quantization import sanity_check
from codeq.resource_cost import SparseBOPCost
from codeq.config import RUNTIME_FIELDS, config_from_dict, default_recipe_name, validate
from codeq.utils.experiments import load_checkpoint, metadata, new_directory, save_checkpoint, save_json


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def optimizer_for(model, cfg):
    groups = quantization.param_groups(model, cfg)
    implementation = {} if cfg.optimizer_impl == "auto" else {cfg.optimizer_impl: True}
    if cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(groups, momentum=cfg.momentum, **implementation)
    elif cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(groups, betas=(0.9, 0.999), eps=1e-8, **implementation)
    else:
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, **implementation)
    if cfg.method == "codeq":
        optimizer.register_step_post_hook(partial(quantization.project_thetas, min_theta_bit=cfg.min_bits / cfg.max_bits))
    return optimizer


def scheduler_for(optimizer, cfg, updates_per_epoch):
    if cfg.schedule == "cosine_epoch" and cfg.min_lr_ratio == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    steps = updates_per_epoch if cfg.schedule == "warmup_cosine_step" else 1
    warmup = cfg.warmup_epochs * steps
    total = cfg.epochs * steps

    def multiplier(update):
        if update < warmup:
            return 0.001 + 0.999 * update / warmup
        progress = min((update - warmup) / max(1, total - warmup), 1.0)
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_epoch(model, loader, optimizer, scheduler, criterion, cfg, device, *,
                resource_cost=None, compression_gradients=None):
    model.train()
    total = torch.zeros((), device=device)
    samples, group_samples = 0, 0
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if cfg.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=cfg.precision == "bf16"):
            loss = criterion(model(x), y)
        if resource_cost is not None:
            loss = loss + cfg.bop_cost_lambda * resource_cost()
        (loss * len(x)).backward()
        group_samples += len(x)
        if (step + 1) % cfg.accum_steps == 0 or step + 1 == len(loader):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            sample = compression_gradients is not None and (step // cfg.accum_steps) % 16 == 0
            if sample:
                before = compression_gradients.before_step()
            optimizer.step()
            if sample:
                compression_gradients.after_step(before)
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
            if cfg.schedule != "cosine_epoch":
                scheduler.step()
        total += loss.detach() * len(x)
        samples += len(x)
        if step == 0 or (step + 1) % (100 * cfg.accum_steps) == 0 or step + 1 == len(loader):
            print(f"  Train batches {step + 1}/{len(loader)} loss {float(total / samples):.4f}", flush=True)
    if samples == 0:
        raise ValueError("Training loader must contain at least one batch")
    if cfg.schedule == "cosine_epoch":
        scheduler.step()
    return float(total / samples)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    top1 = top5 = n = 0
    finite = torch.ones((), device=device, dtype=torch.bool)
    # Evaluation never updates weights. Reuse each exact quantized weight across batches.
    with parametrize.cached():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            output = model(x)
            # Reduce on device and check once per evaluation, without a batch synchronization.
            finite.logical_and_(torch.isfinite(output).all())
            pred = output.topk(5, dim=1).indices
            top1 += (pred[:, 0] == y).sum()
            top5 += (pred == y[:, None]).any(dim=1).sum()
            n += y.numel()
    if n == 0:
        raise ValueError("Validation loader must contain at least one batch")
    if not bool(finite):
        raise FloatingPointError("Nonfinite validation outputs")
    return 100 * float(top1) / n, 100 * float(top5) / n


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_best(out, state):
    save_checkpoint(out / "best.pt", {key: state[key] for key in ("config", "profile", "epoch", "metrics", "model")})


def run(cfg, profile=None, resume=None):
    validate(cfg)
    sanity_check(cfg)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for a CPU run")
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        if cfg.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requires a GPU with BF16 support; choose an Ampere or newer GPU")
        state = None
        if resume is not None:
            checkpoint = Path(resume) / "last.pt" if Path(resume).is_dir() else Path(resume)
            if checkpoint.name != "last.pt":
                raise ValueError("Resume from last.pt; replay the config to start a new experiment")
            out = checkpoint.resolve().parent
        else:
            if profile is None:
                profile = default_recipe_name(cfg)
            if not profile or Path(profile).name != profile or profile in (".", ".."):
                raise ValueError("Invalid profile name")
            out = new_directory(Path(cfg.out_dir) / profile, f"seed_{cfg.seed}").resolve()
        with open(out / ".lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Run is already active: {out}") from error
            if resume is not None:
                _, state = load_checkpoint(checkpoint)
                saved_config = asdict(config_from_dict(state["config"]))
                changed = {k for k, v in asdict(cfg).items() if saved_config[k] != v} - RUNTIME_FIELDS
                if changed:
                    raise ValueError(f"Resume cannot change training settings {sorted(changed)}; replay the config for a new run.")
                profile = state["profile"]
            context = nullcontext()
            if cfg.imagenet_backend:
                from codeq.imagenet import runtime_context
                context = runtime_context(cfg)
            with context:
                return _run(cfg, profile, out, state)


def _run(cfg, profile, out, state):
    seed_everything(cfg.seed)
    # 4-bit activations are sensitive to TF32 rounding in convolutions; the reported numbers use FP32.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cudnn.deterministic = True
    device = torch.device(cfg.device)
    info = metadata(device)
    loader_factory = data.loaders
    if cfg.imagenet_backend:
        from codeq import imagenet
        loader_factory = imagenet.loaders
    if state is not None:
        info["resumed_from_epoch"] = state["epoch"]
    save_json(out / "config.json", asdict(cfg))
    save_json(out / "metadata.json", info)
    print(f"Run: {out}", flush=True)

    train_loader, val_loader = loader_factory(cfg)
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Training and validation loaders must contain at least one batch; check dataset size and batch_size")
    model = models.build(replace(cfg, pretrained=False) if state is not None else cfg).to(device)
    quantization.attach(model, cfg)
    if cfg.channels_last:
        model.to(memory_format=torch.channels_last)
    if state is not None:
        model.load_state_dict(state["model"])
    elif cfg.act_quantizer == "lsq" and min(cfg.input_act_bits, cfg.act_bits) < 32:
        # Initialize before tracing, using training data rather than the
        # tracker's validation examples. Preserve the training RNG sequence.
        calibration_rng = rng_state()
        try:
            quantization.initialize_activations(model, next(iter(train_loader))[0].to(device))
        finally:
            restore_rng(calibration_rng)
    optimizer = optimizer_for(model, cfg)
    scheduler = scheduler_for(optimizer, cfg, math.ceil(len(train_loader) / cfg.accum_steps))
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    model.eval()
    # Retain only the trace examples when validation batches already live on the device.
    tracker = metrics.tracker(model, next(iter(val_loader))[0][:2].to(device, copy=True))
    resource_cost = SparseBOPCost(tracker, cfg) if cfg.bop_cost_lambda > 0 else None
    start_epoch, best = 0, None
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if resource_cost is not None:
            if state.get("resource_cost") is None:
                raise ValueError("Joint BOP cost resume needs its saved bandwidths")
            resource_cost.load_state_dict(state["resource_cost"])
        start_epoch, best = state["epoch"], state["best"]
        # Discard a history tail written after the last successful checkpoint.
        kept = []
        for line in (out / "history.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row["epoch"] <= start_epoch:
                kept.append(json.dumps(row) + "\n")
        temporary = out / "history.jsonl.tmp"
        temporary.write_text("".join(kept))
        temporary.replace(out / "history.jsonl")
        if best["epoch"] == start_epoch:
            save_best(out, state)
        del state["model"], state["optimizer"], state["scheduler"]

    training_rng = state["rng"] if state is not None else rng_state()
    logging = metrics.logging_context(cfg, out, info)

    row = state["metrics"] if state is not None else None
    if row is not None:
        save_json(out / "summary.json", {**row, "best": best, "complete": row["epoch"] == cfg.epochs})
    with logging as logged, open(out / "history.jsonl", "a") as history:
        if logged is not None:
            logged.define_metric("*", step_metric="epoch")
            logged.summary["complete"] = False
            if row is not None and logged.summary.get("epoch", 0) < start_epoch:
                logged.log(metrics.epoch_log(row, optimizer), step=start_epoch, commit=True)
        restore_rng(training_rng)
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            start = time.time()
            if hasattr(train_loader, "set_epoch"):
                train_loader.set_epoch(epoch)
            print(f"{profile} s{cfg.seed} epoch {epoch}/{cfg.epochs} started", flush=True)
            epoch_args = (model, train_loader, optimizer, scheduler, criterion, cfg, device)
            epoch_options = {"resource_cost": resource_cost} if resource_cost is not None else {}
            if cfg.track_compression_gradients:
                epoch_options["compression_gradients"] = metrics.CompressionGradientStats(model, optimizer, cfg)
            loss = train_epoch(*epoch_args, **epoch_options)
            if not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            trained = time.time()
            top1, top5 = evaluate(model, val_loader, device)
            evaluated = time.time()
            row = {"epoch": epoch, "train_loss": loss, "top1": top1, "top5": top5, **metrics.measure(model, tracker)}
            if cfg.quantization_diagnostics and epoch == cfg.epochs:
                from codeq.utils.diagnostics import weight_diagnostics

                row["weight_diagnostics"] = weight_diagnostics(model)
            if cfg.track_compression_gradients:
                row["compression_gradients"] = epoch_options["compression_gradients"].summary()
            if resource_cost is not None:
                with torch.no_grad():
                    cost_fraction = float(resource_cost())
                row.update(soft_bops=100 * cost_fraction, resource_penalty=cfg.bop_cost_lambda * cost_fraction)
            row.update(train_seconds=trained - start, evaluation_seconds=evaluated - trained,
                       epoch_seconds=time.time() - start)
            if epoch == cfg.epochs:
                row["completed_at"] = time.time()
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            print(f"{profile} s{cfg.seed} epoch {epoch}/{cfg.epochs}  loss {loss:.4f}  top1 {top1:.2f}  "
                  f"bops {row['bops']:.4f}%  sparsity {row['sparsity']:.2f}%  bits {row['mean_bits']:.3f}  {time.time() - start:.0f}s", flush=True)
            improved = best is None or (row["top1"], -row["bops"]) > (best["top1"], -best["bops"])
            if improved:
                best = row
            checkpoint = {"config": asdict(cfg), "profile": profile, "epoch": epoch, "metrics": row, "best": best,
                          "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "rng": rng_state()}
            if resource_cost is not None:
                checkpoint["resource_cost"] = resource_cost.state_dict()
            save_checkpoint(out / "last.pt", checkpoint)
            if improved:
                save_best(out, checkpoint)
            save_json(out / "summary.json", {**row, "best": best, "complete": epoch == cfg.epochs})
            if logged is not None:
                logged.log(metrics.epoch_log(row, optimizer), step=epoch, commit=True)
                restore_rng(checkpoint["rng"])
        if logged is not None:
            logged.summary.update({"complete": True, "best_top1": best["top1"],
                                   "best_bops": best["bops"], "best_epoch": best["epoch"],
                                   "final_top1": row["top1"], "final_bops": row["bops"],
                                   "final_sparsity": row["sparsity"]})
    return {**row, "best": best, "run_dir": str(out)}
