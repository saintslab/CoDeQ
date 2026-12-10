import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from codeq import data, imagenet
from codeq.config import BASE_CONFIGS, QUANTIZER_VARIANTS, BertConfig, Config, load_config
from codeq.utils.profiles import PROFILES
from codeq.train import run


def random_loaders(cfg):
    size = 32 if cfg.dataset == "cifar10" else 224
    images = torch.randn(3 * cfg.batch_size, 3, size, size, generator=torch.Generator().manual_seed(0))
    labels = torch.randint(data.NUM_CLASSES[cfg.dataset], (3 * cfg.batch_size,), generator=torch.Generator().manual_seed(0))
    return (
        DataLoader(TensorDataset(images[: 2 * cfg.batch_size], labels[: 2 * cfg.batch_size]), cfg.batch_size, shuffle=True),
        DataLoader(TensorDataset(images[2 * cfg.batch_size :], labels[2 * cfg.batch_size :]), cfg.batch_size),
    )


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    monkeypatch.setattr(data, "loaders", random_loaders)
    monkeypatch.setattr(imagenet, "loaders", random_loaders)


def smoke_run(cfg, tmp_path, **overrides):
    settings = {"epochs": 1, "warmup_epochs": 0, "pretrained": False, "batch_size": 8,
                "accum_steps": 1, "workers": 0, "precision": "fp32", "device": "cpu", "out_dir": str(tmp_path)}
    if cfg.dataset == "imagenet":
        settings.update(imagenet_backend="pytorch", cuda_prefetch=False, imagenet_cache_validation=False,
                        imagenet_scratch_dir="", channels_last=False, cudnn_benchmark=False)
    return run(replace(cfg, **(settings | overrides)), "smoke")


@pytest.mark.parametrize("name", [name for name, cfg in PROFILES.items() if not isinstance(cfg, BertConfig)])
def test_every_vision_profile_trains_and_reports(name, tmp_path):
    result = smoke_run(PROFILES[name], tmp_path)
    assert all(math.isfinite(result[key]) for key in ("train_loss", "top1", "bops", "sparsity", "mean_bits"))
    out = Path(result["run_dir"])
    assert (out / "summary.json").exists()
    assert (out / "history.jsonl").exists()
    assert (out / "last.pt").exists()
    assert (out / "best.pt").exists()


@pytest.mark.parametrize("method,learn_bits", [("dense", False), ("codeq", False), ("codeq", True)])
def test_simplevit_base_trains_without_a_paper_profile(method, learn_bits, tmp_path):
    cfg = replace(BASE_CONFIGS["simplevit"], method=method, learn_bits=learn_bits, epochs=1,
                  batch_size=2, workers=0, device="cpu", out_dir=str(tmp_path))
    result = run(cfg, "simplevit")
    assert all(math.isfinite(result[key]) for key in ("train_loss", "top1", "bops", "sparsity", "mean_bits"))


@pytest.mark.slow
@pytest.mark.parametrize("model", ["deit_tiny", "vit_small"])
def test_vision_imagenet_bases_train_and_save_checkpoints(model, tmp_path):
    cfg = replace(BASE_CONFIGS[model], pretrained=False, learn_bits=True, epochs=1,
                  warmup_epochs=0, batch_size=2, accum_steps=2, workers=0,
                  device="cpu", out_dir=str(tmp_path))
    result = run(cfg, model)
    assert all(math.isfinite(result[key]) for key in ("train_loss", "top1", "bops", "sparsity", "mean_bits"))
    assert 0 < result["bops"] < 100
    out = Path(result["run_dir"])
    assert (out / "best.pt").is_file() and (out / "last.pt").is_file()
    assert load_config(out / "config.json") == cfg


@pytest.mark.parametrize("model", ["resnet20", "simplevit"])
@pytest.mark.parametrize("variant", QUANTIZER_VARIANTS)
def test_each_ablation_trains_both_models_and_saves_checkpoints(model, variant, tmp_path):
    cfg = replace(BASE_CONFIGS[model], quantizer_variant=variant, epochs=1, batch_size=2,
                  workers=0, device="cpu", out_dir=str(tmp_path))
    result = run(cfg, model)
    assert all(math.isfinite(result[key]) for key in ("train_loss", "top1", "bops", "sparsity", "mean_bits"))
    out = Path(result["run_dir"])
    assert (out / "best.pt").is_file() and (out / "last.pt").is_file()



def test_dense_is_the_bops_baseline(tmp_path):
    result = smoke_run(Config(method="dense"), tmp_path)
    assert result["bops"] == pytest.approx(100)
    assert result["sparsity"] == 0


def test_w4_bops_is_density_times_one_eighth(tmp_path):
    result = smoke_run(Config(method="codeq"), tmp_path)
    assert result["bops"] == pytest.approx(12.5 * (1 - result["sparsity"] / 100), rel=1e-3)


def test_compression_gradient_tracking_reports_sampled_steps(tmp_path):
    result = smoke_run(BASE_CONFIGS["resnet20"], tmp_path, learn_bits=True,
                       quantizer_variant="deadzone_clamped",
                       bit_backward="adjacent", bop_cost_lambda=10., bop_cost_density="retained_span",
                       track_compression_gradients=True)
    record = result["compression_gradients"]
    assert record["samples"] == 1
    assert record["inward_bit_proposals"] >= record["blocked_inward_bit_proposals"] >= 0
    for name in ("dz", "bit"):
        assert all(math.isfinite(value) for value in record[name].values())
        assert record[name]["rms_step"] > 0


def test_activation_bits_enter_bops(tmp_path):
    a32 = smoke_run(Config(method="codeq"), tmp_path / "a32")
    a8 = smoke_run(Config(method="codeq"), tmp_path / "a8", input_act_bits=8, act_bits=8)
    assert a8["bops"] == pytest.approx(a32["bops"] / 4, rel=1e-3)


@pytest.mark.parametrize("model", ["resnet20", "simplevit"])
def test_lsq_activations_train_and_save_initialized_scales(model, tmp_path):
    cfg = replace(BASE_CONFIGS[model], act_quantizer="lsq", input_act_bits=8, act_bits=4,
                  epochs=1, batch_size=2, workers=0, device="cpu", out_dir=str(tmp_path))
    result = run(cfg, model)
    assert all(math.isfinite(result[key]) for key in ("train_loss", "top1", "bops"))
    checkpoint = torch.load(Path(result["run_dir"]) / "last.pt", weights_only=False)
    initialized = [value for name, value in checkpoint["model"].items() if name.endswith("act_quant.initialized")]
    assert initialized and all(bool(value) for value in initialized)
    assert any(group["name"] == "act" and group["weight_decay"] == 0 for group in checkpoint["optimizer"]["param_groups"])
    assert load_config(Path(result["run_dir"]) / "config.json") == cfg


def test_learned_bits_enter_bops(tmp_path):
    cfg = replace(BASE_CONFIGS["vgg7_hidden_bn"], learn_bits=True, lr=0., dz_lr=0., bit_lr=0.)
    w8 = smoke_run(cfg, tmp_path / "w8", init_theta_bit=1.)
    w5 = smoke_run(cfg, tmp_path / "w5", init_theta_bit=5 / 8)
    assert w8["mean_bits"] == 8 and w5["mean_bits"] == 5
    assert w5["bops"] == pytest.approx(w8["bops"] * 5 / 8, rel=0.02)
