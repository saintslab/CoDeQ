"""BERT/SQuAD runner using CoDeQ's quantizers, optimizer and native run records."""
import fcntl
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from codeq import models, quantization
from codeq.config import BertConfig, RUNTIME_FIELDS, config_from_dict, default_recipe_name, validate
from codeq.resource_cost import SparseBOPCost
from codeq.train import optimizer_for, restore_rng, rng_state, seed_everything
from codeq.utils import metrics
from codeq.utils.experiments import load_checkpoint, metadata, new_directory, save_checkpoint, save_json
from llm import data, models as bert_models
from llm.evaluation import autocast, evaluate


def scheduler_for(optimizer, cfg, updates_per_epoch):
    total = cfg.epochs * updates_per_epoch
    warmup = int(cfg.warmup_ratio * total)

    def multiplier(update):
        if update < warmup:
            return update / max(1, warmup)
        return max(0.0, (total - update) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_epoch(model, loader, optimizer, scheduler, scaler, cfg, device, *, resource_cost=None):
    model.train()
    total = torch.zeros((), device=device)
    samples = group_samples = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        size = batch["input_ids"].shape[0]
        with autocast(cfg, device):
            loss = model(**batch, return_dict=True).loss
        if resource_cost is not None:
            loss = loss + cfg.bop_cost_lambda * resource_cost()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite BERT training loss")
        scaler.scale(loss * size).backward()
        total += loss.detach().float() * size
        samples += size
        group_samples += size
        if (step + 1) % cfg.accum_steps == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            group_samples = 0
            if (step + 1) // cfg.accum_steps % 100 == 0:
                print(f"  BERT batches {step + 1}/{len(loader)} loss {float(total / samples):.4f}", flush=True)
    if not samples:
        raise ValueError("BERT training loader must contain at least one batch")
    return float(total / samples)


def save_best(out, checkpoint):
    save_checkpoint(out / "best.pt", {key: checkpoint[key] for key in
                                     ("config", "profile", "epoch", "metrics", "model", "model_config")})


def run(cfg, profile=None, resume=None):
    validate(cfg)
    if not isinstance(cfg, BertConfig):
        raise ValueError("Use llm with a BERT/SQuAD config")
    quantization.sanity_check(cfg)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for a smoke run")
    if cfg.precision == "fp16" and device.type != "cuda":
        raise ValueError("BERT FP16 training requires CUDA; use fp32 on CPU")
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with context:
        if cfg.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("BF16 requires an Ampere or newer GPU; use fp16 for a T4")
        state = None
        if resume is not None:
            checkpoint = Path(resume) / "last.pt" if Path(resume).is_dir() else Path(resume)
            if checkpoint.name != "last.pt":
                raise ValueError("Resume from last.pt; best.pt is for evaluation")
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
                saved = asdict(config_from_dict(state["config"]))
                changed = {key for key, value in asdict(cfg).items() if saved[key] != value} - RUNTIME_FIELDS
                if changed:
                    raise ValueError(f"Resume cannot change training settings {sorted(changed)}; replay for a fresh run")
                profile = state["profile"]
            return _run(cfg, profile, out, state)


def _run(cfg, profile, out, state):
    seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(cfg.device)
    info = metadata(device)
    info.update(task="SQuAD 1.1", evaluation_split="validation", primary_metric="f1",
                bops_scope=f"Linear layers per {cfg.max_seq_length}-token sequence; dense W32/A32 reference")
    if state is not None:
        info["resumed_from_epoch"] = state["epoch"]
    save_json(out / "config.json", asdict(cfg))
    save_json(out / "metadata.json", info)
    print(f"Run: {out}", flush=True)
    bundle = data.loaders(cfg)
    if not len(bundle.train_loader) or not len(bundle.eval_loader):
        raise ValueError("SQuAD training and validation loaders must contain at least one batch")
    model = (bert_models.from_config(state["model_config"]) if state is not None else models.build(cfg)).to(device)
    quantization.attach(model, cfg)
    if state is not None:
        model.load_state_dict(state["model"])
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = optimizer_for(model, cfg)
    scheduler = scheduler_for(optimizer, cfg, math.ceil(len(bundle.train_loader) / cfg.accum_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.precision == "fp16")
    model.eval()
    batch = next(iter(bundle.eval_loader))
    example = tuple(batch[key][:1].to(device) for key in ("input_ids", "attention_mask", "token_type_ids"))
    tracker = metrics.tracker(model, example, include=(nn.Linear,))
    resource_cost = SparseBOPCost(tracker, cfg, include=(nn.Linear,)) if cfg.bop_cost_lambda else None
    start_epoch, best = 0, None
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if resource_cost is not None:
            resource_cost.load_state_dict(state["resource_cost"])
        start_epoch, best = state["epoch"], state["best"]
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
    row = state["metrics"] if state is not None else None
    if row is not None:
        save_json(out / "summary.json", {**row, "best": best, "complete": start_epoch == cfg.epochs})
    with metrics.logging_context(cfg, out, info) as logged, open(out / "history.jsonl", "a") as history:
        if logged is not None:
            logged.define_metric("*", step_metric="epoch")
            logged.summary["complete"] = False
        restore_rng(training_rng)
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            start = time.time()
            loss = train_epoch(model, bundle.train_loader, optimizer, scheduler, scaler, cfg, device,
                               resource_cost=resource_cost)
            trained = time.time()
            evaluation, predictions = evaluate(model, bundle, cfg, device)
            evaluated = time.time()
            row = {"epoch": epoch, "train_loss": loss, **evaluation, **metrics.measure(model, tracker)}
            if resource_cost is not None:
                with torch.no_grad():
                    fraction = float(resource_cost())
                row.update(soft_bops=100 * fraction, resource_penalty=cfg.bop_cost_lambda * fraction)
            row.update(train_seconds=trained - start, evaluation_seconds=evaluated - trained,
                       epoch_seconds=time.time() - start)
            if epoch == cfg.epochs:
                row["completed_at"] = time.time()
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            save_json(out / "predictions.json", predictions)
            print(f"{profile} s{cfg.seed} epoch {epoch}/{cfg.epochs} loss {loss:.4f} "
                  f"F1 {row['f1']:.2f} EM {row['exact_match']:.2f} bops {row['bops']:.4f}% "
                  f"sparsity {row['sparsity']:.2f}% bits {row['mean_bits']:.3f} {time.time() - start:.0f}s", flush=True)
            improved = best is None or (row["f1"], row["exact_match"], -row["bops"]) > (best["f1"], best["exact_match"], -best["bops"])
            if improved:
                best = row
            checkpoint = {"config": asdict(cfg), "profile": profile, "epoch": epoch, "metrics": row, "best": best,
                          "model": model.state_dict(), "model_config": model.config.to_dict(),
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "scaler": scaler.state_dict(), "rng": rng_state()}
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
            logged.summary.update(complete=True, best_f1=best["f1"], best_epoch=best["epoch"],
                                  final_f1=row["f1"], final_exact_match=row["exact_match"], final_bops=row["bops"])
    return {**row, "best": best, "run_dir": str(out)}
