"""ImageNet backend isolation, epoch ordering, launch defaults, and resume."""
from contextlib import nullcontext
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import train as cli
from codeq import imagenet, train
from codeq.imagenet import data as imagenet_data
from codeq.imagenet.dali import DaliTrainLoader
from codeq.config import BASE_CONFIGS, IMAGENET_CONFIGS, Config, validate


def test_epoch_order_changes_and_can_be_reconstructed_after_resume():
    samples = [(str(index), index) for index in range(101)]
    cfg = IMAGENET_CONFIGS["deit_tiny"]
    loader = DaliTrainLoader(cfg, samples)
    loader.set_epoch(1)
    first = loader.epoch_samples()
    loader.set_epoch(2)
    second = loader.epoch_samples()
    resumed = DaliTrainLoader(cfg, samples)
    resumed.set_epoch(2)
    assert first != second == resumed.epoch_samples()
    assert sorted(first) == sorted(second) == sorted(samples)
    assert samples == [(str(index), index) for index in range(101)]


def test_last_partial_batch_is_retained():
    cfg = replace(IMAGENET_CONFIGS["deit_tiny"], batch_size=4)
    assert len(DaliTrainLoader(cfg, [(str(i), i) for i in range(9)])) == 3


@pytest.mark.parametrize("cfg", [
    replace(Config(), imagenet_backend="dali"),
    replace(IMAGENET_CONFIGS["deit_tiny"], device="cpu"),
    replace(IMAGENET_CONFIGS["deit_tiny"], cuda_prefetch=True),
    replace(IMAGENET_CONFIGS["deit_tiny"], imagenet_backend="unknown"),
    replace(Config(), imagenet_randaugment="on"),
    replace(Config(), imagenet_cache_validation=True),
    replace(IMAGENET_CONFIGS["deit_tiny"], imagenet_random_erasing="invalid"),
])
def test_invalid_backend_fails_before_creating_a_run(cfg, tmp_path):
    with pytest.raises(ValueError):
        train.run(replace(cfg, out_dir=str(tmp_path)))
    assert not list(tmp_path.iterdir())


def test_cifar_and_regular_imagenet_keep_their_existing_defaults():
    assert BASE_CONFIGS["resnet20"] == replace(
        Config(), quantizer_variant="deadzone_clamped",
        init_theta_dz=.995, init_theta_bit=.995,
    )
    assert BASE_CONFIGS["deit_tiny"].imagenet_backend == ""
    assert BASE_CONFIGS["deit_tiny"].precision == "fp32"


@pytest.mark.parametrize("fails", [False, True])
def test_imagenet_threads_are_restored_before_a_later_cifar_run(monkeypatch, tmp_path, fails):
    previous = torch.get_num_threads()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    observed = []

    def execute(cfg, *args):
        observed.append((cfg.dataset, torch.get_num_threads()))
        if cfg.dataset == "imagenet" and fails:
            raise RuntimeError("test training failure")
        return {}

    monkeypatch.setattr(train, "_run", execute)
    try:
        torch.set_num_threads(4)
        cfg = replace(IMAGENET_CONFIGS["deit_tiny"], out_dir=str(tmp_path))
        if fails:
            with pytest.raises(RuntimeError, match="test training failure"):
                train.run(cfg, "imagenet")
        else:
            train.run(cfg, "imagenet")
        assert torch.get_num_threads() == 4
        train.run(replace(BASE_CONFIGS["resnet20"], device="cpu", out_dir=str(tmp_path)), "cifar")
        assert observed == [("imagenet", 1), ("cifar10", 4)]
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(previous)


def test_imagenet_augmentation_options_preserve_pytorch_validation(tmp_path):
    from PIL import Image
    from timm.data.auto_augment import RandAugment
    from timm.data.random_erasing import RandomErasing

    for split in ("train", "val"):
        folder = tmp_path / split / "class0"
        folder.mkdir(parents=True)
        Image.new("RGB", (256, 272), (80, 120, 160)).save(folder / "sample.JPEG")
    cfg = replace(IMAGENET_CONFIGS["deit_tiny"], imagenet_backend="pytorch", data_dir=str(tmp_path))
    _, baseline = imagenet_data.datasets(cfg)
    for rand, erase in [(False, False), (True, False), (True, True), (False, True)]:
        training, validation = imagenet_data.datasets(replace(cfg, imagenet_randaugment="on" if rand else "off",
                                                   imagenet_random_erasing="on" if erase else "off"))
        ops = training.transform.transforms
        assert any(isinstance(op, RandAugment) for op in ops) == rand
        assert any(isinstance(op, RandomErasing) for op in ops) == erase
        assert training[0][0].shape == (3, 224, 224)
        assert torch.equal(validation[0][0], baseline[0][0])


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_dali_is_a_model_independent_imagenet_backend(model):
    cfg = IMAGENET_CONFIGS[model]
    validate(cfg)
    assert cfg.imagenet_backend == "dali" and not cfg.cuda_prefetch


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_validation_cache_preserves_exact_inputs_and_rng(model, tmp_path, monkeypatch):
    from PIL import Image
    from codeq import data

    for split in ("train", "val"):
        for label in ("class0", "class1"):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            for index in range(3 if label == "class0" else 2):
                shape = (269 + index, 291 - index, 3)
                pixels = torch.randint(256, shape, generator=torch.Generator().manual_seed(index),
                                       dtype=torch.uint8)
                Image.fromarray(pixels.numpy()).save(folder / f"{index}.JPEG")
    monkeypatch.setitem(data.NUM_CLASSES, "imagenet", 2)
    cfg = replace(IMAGENET_CONFIGS[model], imagenet_backend="pytorch", data_dir=str(tmp_path),
                  device="cpu", precision="fp32", batch_size=2, workers=0,
                  imagenet_cache_validation=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        _, original = imagenet.loaders(cfg)
        expected = list(original)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(42)
        _, cached = imagenet.loaders(replace(cfg, imagenet_cache_validation=True))
        assert len(cached) == len(expected)
        for (images, labels), (reference, targets) in zip(cached, expected):
            assert torch.equal(images, reference)
            assert torch.equal(labels, targets)
        assert torch.equal(torch.get_rng_state(), expected_rng)


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_validation_cache_comparison_detects_corrupted_pixels(model, tmp_path, monkeypatch):
    from codeq.imagenet import validation_cache

    original = validation_cache.cache_validation

    def corrupted(loader, device):
        cached = original(loader, device)
        cached.lookup.add_(1)
        return cached

    monkeypatch.setattr(validation_cache, "cache_validation", corrupted)
    # Reuse the full equivalence check: an error only in cached pixels must fail.
    with pytest.raises(AssertionError):
        test_validation_cache_preserves_exact_inputs_and_rng(model, tmp_path, monkeypatch)


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_imagenet_cli_uses_separate_defaults_and_preserves_overrides(monkeypatch, precision):
    actual = []
    def run(cfg, *args, **kwargs):
        actual.append(cfg)
        return dict(run_dir="example", top1=0, bops=0, sparsity=0, mean_bits=4)
    monkeypatch.setattr(train, "run", run)
    monkeypatch.setattr(sys, "argv", ["train_imagenet.py", "--base", "deit_tiny", "--precision", precision,
                                      "--channels_last", "false", "--cudnn_benchmark", "false"])
    cli.main(imagenet=True)
    assert actual == [replace(IMAGENET_CONFIGS["deit_tiny"], precision=precision,
                              channels_last=False, cudnn_benchmark=False)]
    validate(actual[0])


def test_saved_imagenet_settings_are_not_overwritten_by_launch_defaults(monkeypatch, tmp_path):
    from dataclasses import asdict
    cfg = replace(IMAGENET_CONFIGS["deit_tiny"], precision="fp32", channels_last=False, batch_size=16)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(asdict(cfg)))
    actual = []
    def run(cfg, *args, **kwargs):
        actual.append(cfg)
        return dict(run_dir="example", top1=0, bops=0, sparsity=0, mean_bits=4)
    monkeypatch.setattr(train, "run", run)
    monkeypatch.setattr(sys, "argv", ["train_imagenet.py", "--resume", str(tmp_path)])
    cli.main(imagenet=True)
    assert actual == [cfg]


def test_dali_backend_uses_shared_training_and_advances_epochs(monkeypatch, tmp_path):
    class EpochLoader:
        def __init__(self): self.epoch = 0; self.seen = []
        def set_epoch(self, epoch): self.epoch = epoch
        def __len__(self): return 2
        def __iter__(self):
            self.seen.append(self.epoch)
            gen = torch.Generator().manual_seed(self.epoch)
            for _ in range(2):
                yield torch.randn(2, 3, 4, 4, generator=gen), torch.tensor([0, 1])
    loader = EpochLoader()
    monkeypatch.setattr(imagenet, "loaders", lambda cfg: (loader, [(torch.ones(2, 3, 4, 4), torch.tensor([0, 1]))]))
    monkeypatch.setattr(train.data, "loaders", lambda cfg: pytest.fail("DALI reached the regular loader"))
    monkeypatch.setattr(train.models, "build", lambda cfg: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 1000)))
    # Exercise dispatch/checkpoint handling without CUDA or optional DALI installed.
    cfg = replace(IMAGENET_CONFIGS["deit_tiny"], imagenet_backend="pytorch", device="cpu", pretrained=False,
                  precision="fp32", channels_last=False, epochs=2, warmup_epochs=0,
                  workers=0, out_dir=str(tmp_path))
    result = train.run(cfg)
    out = Path(result["run_dir"])
    assert loader.seen == [1, 2]
    assert (out / "last.pt").is_file() and (out / "best.pt").is_file()
    assert json.loads((out / "config.json").read_text())["imagenet_backend"] == "pytorch"
    checkpoint = torch.load(out / "last.pt", weights_only=False)
    assert checkpoint["epoch"] == 2
