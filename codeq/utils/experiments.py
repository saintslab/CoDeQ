"""Run records, checkpoints and completed-result grouping."""
import json
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from codeq.config import config_key, load_config, validate
from codeq.models.registry import get_model_spec


def run_trial(cfg, profile=None, resume=None):
    """Dispatch sweeps without coupling the vision and language training loops."""
    if get_model_spec(cfg).backend == "transformers":
        from llm.train import run
    else:
        from codeq.train import run
    return run(cfg, profile, resume=resume)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def new_directory(root, label):
    if not label or Path(label).name != label or label in (".", ".."):
        raise ValueError("The run label must be a single directory name.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(root) / f"{label}_{stamp}-{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def metadata(device="cpu"):
    """Informational runtime details; never required for resume or result export."""
    import torch

    packages = {}
    for name in ("torch", "torchvision", "timm", "torch-weighttracker", "numpy", "pillow", "fvcore", "einops", "wandb", "transformers", "datasets"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
    }


def load_checkpoint(path):
    import torch

    path = Path(path)
    if path.is_dir():
        path = path / "last.pt"
    # Full training checkpoints include Python/NumPy RNG state. Load only checkpoints you trust.
    return path, torch.load(path, map_location="cpu", weights_only=False)


def save_checkpoint(path, state):
    import torch

    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_run(directory):
    """Read a completed current-format run and verify its final-epoch evidence."""
    directory = Path(directory)
    cfg = load_config(directory / "config.json")
    validate(cfg)
    summary = json.loads((directory / "summary.json").read_text())
    if not summary.get("complete") or summary.get("epoch") != cfg.epochs:
        raise ValueError(f"Run is incomplete or nonfinal: {directory}")
    completed_at = summary.get("completed_at")
    if type(completed_at) not in (int, float) or not math.isfinite(completed_at) or completed_at <= 0:
        raise ValueError(f"Missing or invalid completion time: {directory}")
    history_path = directory / "history.jsonl"
    if not history_path.is_file():
        raise ValueError(f"Epoch history missing: {directory}")
    try:
        history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed epoch history: {directory}") from error
    if [row.get("epoch") for row in history] != list(range(1, cfg.epochs + 1)):
        raise ValueError(f"History is incomplete or unordered: {directory}")
    task_metrics = ("f1", "exact_match") if get_model_spec(cfg).primary_metric == "f1" else ("top1",)
    for row in history:
        for key in (*task_metrics, "bops", "sparsity", "mean_bits"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Nonfinite or missing {key}: {directory}")
    if {key: value for key, value in summary.items() if key not in ("best", "complete")} != history[-1]:
        raise ValueError(f"Summary/history mismatch: {directory}")
    return cfg, summary, history


def completed_runs(roots, *, model=None, diagnostics=False):
    """Group native results by training settings, keeping the latest completed seed attempt."""
    groups = {}
    paths = {path.resolve() for root in roots for path in Path(root).rglob("summary.json")}
    for path in sorted(paths):
        result = json.loads(path.read_text())
        if not result.get("complete") or (diagnostics and "weight_diagnostics" not in result):
            continue
        cfg, result, history = read_run(path.parent)
        if model is not None and cfg.model != model:
            continue
        group = groups.setdefault(config_key(cfg), {})
        previous = group.get(cfg.seed)
        if previous is None or result["completed_at"] > previous[2]["completed_at"]:
            group[cfg.seed] = (cfg, path, result, history)
    return [list(group[seed] for seed in sorted(group)) for group in groups.values()]
