"""Fresh-process CLI resume with assertions before the first resumed update."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

from codeq import train
from codeq.utils.experiments import load_checkpoint


def same(left, right):
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left.detach().cpu(), right.detach().cpu())
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        timing = {"train_seconds", "evaluation_seconds", "epoch_seconds", "completed_at"}
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left if key not in timing)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(x, y) for x, y in zip(left, right))
    return left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resume", type=Path)
    source.add_argument("--config", type=Path)
    parser.add_argument("--interrupt-after", type=int)
    args = parser.parse_args()
    path, checkpoint = load_checkpoint(args.resume) if args.resume else (None, None)
    original = train.train_epoch
    checked = False
    calls = 0

    def epoch(model, loader, optimizer, scheduler, criterion, cfg, device, **kwargs):
        nonlocal checked, calls
        calls += 1
        if args.interrupt_after is not None and calls == args.interrupt_after + 1:
            raise RuntimeError("smoke interruption after a saved epoch")
        if checkpoint is not None and not checked:
            cost = kwargs.get("resource_cost")
            checks = {
                "model": same(model.state_dict(), checkpoint["model"]),
                "optimizer": same(optimizer.state_dict(), checkpoint["optimizer"]),
                "scheduler": same(scheduler.state_dict(), checkpoint["scheduler"]),
                "resource_cost": same(cost.state_dict() if cost else None, checkpoint.get("resource_cost")),
                "rng": same(train.rng_state(), checkpoint["rng"]),
            }
            (path.parent / "resume_restore.json").write_text(json.dumps(checks, indent=2) + "\n")
            assert all(checks.values()), checks
            checked = True
        return original(model, loader, optimizer, scheduler, criterion, cfg, device, **kwargs)

    train.train_epoch = epoch
    flag, value = ("--resume", args.resume) if args.resume else ("--config", args.config)
    sys.argv = ["train_imagenet.py", flag, str(value)]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "train_imagenet.py"), run_name="__main__")
    except RuntimeError as error:
        if args.interrupt_after is None or str(error) != "smoke interruption after a saved epoch":
            raise
    if checkpoint is not None:
        assert checked, "The diagnostic did not execute a resumed update"


if __name__ == "__main__":
    main()
