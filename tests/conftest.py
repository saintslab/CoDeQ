"""Small synthetic fixtures shared by workflow and result tests."""
import json
import random
import time
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from codeq import train
from codeq.config import Config
from codeq.utils.experiments import save_json

# Small CPU sanity runs are much faster without thread-pool oversubscription.
torch.set_num_threads(1)


class ToyData(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        noise = random.random() + np.random.random() + torch.rand(())
        return torch.full((3, 4, 4), index / 10) + noise, index


def numpy_collate(samples):
    # Pickle tiny toy batches without macOS's sandbox-restricted torch_shm_manager.
    images, labels = zip(*samples)
    return np.stack(images), np.asarray(labels, dtype=np.int64)


class ToyDataLoader(DataLoader):
    def __iter__(self):
        batches = super().__iter__()
        return ((torch.from_numpy(images), torch.from_numpy(labels)) for images, labels in batches)


@pytest.fixture
def tiny_run(monkeypatch, tmp_path):
    monkeypatch.setattr(train.data, "loaders", lambda cfg: (
        ToyDataLoader(ToyData(), batch_size=2, shuffle=True, num_workers=cfg.workers, collate_fn=numpy_collate),
        ToyDataLoader(ToyData(), batch_size=2, num_workers=cfg.workers, collate_fn=numpy_collate),
    ))
    monkeypatch.setattr(train.models, "build", lambda cfg: nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(0.25), nn.Linear(4, 10),
    ))
    return Config(epochs=2, workers=0, batch_size=2, learn_bits=True, out_dir=str(tmp_path), device="cpu")


@pytest.fixture
def write_run():
    """Write coherent current-format records; corruption is explicit in each test."""
    def write(path, cfg=None, *, top1=90., bops=2., complete=True, info=None, diagnostics=None, completed_at=None):
        cfg = cfg if cfg is not None else Config(epochs=2)
        path.mkdir(parents=True, exist_ok=True)
        history = [{"epoch": epoch, "top1": top1, "bops": bops, "sparsity": 50.,
                    "mean_bits": float(cfg.w_bits), "layers": {}} for epoch in range(1, cfg.epochs + 1)]
        history[-1]["completed_at"] = time.time() if completed_at is None else completed_at
        if diagnostics is not None:
            history[-1]["weight_diagnostics"] = diagnostics
        save_json(path / "config.json", asdict(cfg))
        if info is not None:
            save_json(path / "metadata.json", info)
        (path / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
        save_json(path / "summary.json", {**history[-1], "best": history[-1], "complete": complete})
        return path
    return write
