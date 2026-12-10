"""Optional CUDA integration checks: real loader, tail handling and resume.

Run in the ImageNet environment on a GPU. CODEQ_IMAGENET_TEST_ROOT may point
at full ImageNet; the fixture links one real JPEG per class into node-local tmp.
Without it, tiny generated JPEGs keep this check independent of the dataset.
"""
import gc
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from codeq import imagenet, train
from codeq.config import IMAGENET_CONFIGS
from codeq.utils.experiments import load_checkpoint
from tests.imagenet_resume_worker import same

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Optional DALI CUDA integration")


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    pytest.importorskip("nvidia.dali")
    from PIL import Image
    root = tmp_path_factory.mktemp("imagenet-dali")
    source = os.environ.get("CODEQ_IMAGENET_TEST_ROOT")
    if source:
        names = sorted(path.name for path in (Path(source) / "train").iterdir() if path.is_dir())
        assert len(names) == 1000
    else:
        names = [f"class{index:04d}" for index in range(1000)]
        image = root / "image.JPEG"
        pixels = torch.randint(256, (272, 256, 3), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(991))
        Image.fromarray(pixels.numpy()).save(image)
    for split in ("train", "val"):
        for name in names:
            directory = root / split / name
            directory.mkdir(parents=True)
            path = next(path for path in (Path(source) / split / name).iterdir() if path.is_file()) if source else image
            (directory / "image.JPEG").symlink_to(path)
    return root


def settings(images, tmp_path, model="deit_tiny", **overrides):
    values = dict(epochs=2, warmup_epochs=0, pretrained=False, batch_size=512, workers=4,
                  data_dir=str(images), out_dir=str(tmp_path), imagenet_scratch_dir=str(tmp_path / "staged"),
                  quantizer_variant="deadzone_clamped", learn_bits=True,
                  bit_backward="adjacent",
                  bop_cost_lambda=2.5, bop_cost_density="retained_span",
                  dz_lr=5e-5, bit_lr=5e-5, dz_weight_decay=0.)
    return replace(IMAGENET_CONFIGS[model], **(values | overrides))


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_dali_partial_tail_and_repeatable_epoch(images, tmp_path, model):
    cfg = settings(images, tmp_path, model)
    loader, _ = imagenet.loaders(cfg)
    loader.set_epoch(2)
    def capture():
        train.seed_everything(cfg.seed)
        labels, preview, sizes = [], [], []
        for x, y in loader:
            assert x.is_cuda and y.is_cuda and x.dtype == torch.float32
            assert tuple(x.shape[1:]) == (3, 224, 224)
            labels.extend(y.cpu().tolist())
            sizes.append(len(y))
            preview.append(x[:2].cpu())
        return labels, preview, sizes
    labels, preview, sizes = capture()
    again, replay, repeated_sizes = capture()
    assert sorted(labels) == list(range(1000))
    assert sizes == repeated_sizes == [512, 488]
    assert labels == again
    assert all(torch.equal(a, b) for a, b in zip(preview, replay))


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
@pytest.mark.parametrize("autotune", [False, True], ids=["fixed-kernels", "autotuned"])
def test_dali_training_checkpoint_resume(images, tmp_path, model, autotune):
    from codeq.imagenet.validation_cache import CachedValidation

    cfg = settings(images, tmp_path, model, cudnn_benchmark=autotune)
    _, cached = imagenet.loaders(cfg)
    _, reference = imagenet.loaders(replace(cfg, imagenet_cache_validation=False))
    assert isinstance(cached, CachedValidation)
    for (pixels, labels), (expected_pixels, expected_labels) in zip(cached, reference, strict=True):
        assert torch.equal(pixels, expected_pixels.cuda())
        assert torch.equal(labels, expected_labels)
    ready = json.loads((Path(cfg.imagenet_scratch_dir) / ".ready").read_text())
    assert ready["train_images"] == ready["validation_images"] == 1000
    assert not next((Path(cfg.imagenet_scratch_dir) / "train").rglob("*.JPEG")).is_symlink()
    del cached, reference, pixels, expected_pixels
    gc.collect()
    torch.cuda.empty_cache()
    root = Path(__file__).resolve().parents[1]
    for name in ("whole", "interrupted"):
        (tmp_path / f"{name}.json").write_text(json.dumps(asdict(cfg)))
    # Fresh interpreters prevent earlier tests' cuDNN plan caches changing policy.
    subprocess.run([sys.executable, "-u", "train_imagenet.py", "--config", str(tmp_path / "whole.json")],
                   cwd=root, check=True, timeout=180)
    expected = next((tmp_path / "whole").iterdir())
    _, checkpoint = load_checkpoint(expected)
    subprocess.run([sys.executable, "-u", "-m", "tests.imagenet_resume_worker",
                    "--config", str(tmp_path / "interrupted.json"), "--interrupt-after", "1"],
                   cwd=root, check=True, timeout=180)
    directory = next((Path(cfg.out_dir) / "interrupted").iterdir())
    assert load_checkpoint(directory)[1]["epoch"] == 1
    gc.collect()
    torch.cuda.empty_cache()
    # Exercise the actual CLI from a fresh interpreter, including rebuilt caches.
    subprocess.run([sys.executable, "-u", "-m", "tests.imagenet_resume_worker", "--resume", str(directory)],
                   cwd=root, check=True, timeout=180)
    _, resumed = load_checkpoint(directory)
    assert all(json.loads((directory / "resume_restore.json").read_text()).values())
    if not autotune:
        # Fixed cuDNN kernels make the stronger cross-process equality contract.
        assert same(checkpoint["metrics"], resumed["metrics"])
        assert same(checkpoint["model"], resumed["model"])
        assert same(checkpoint["optimizer"], resumed["optimizer"])
        histories = [[json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
                     for run in (expected, directory)]
        assert same(*histories)
    else:
        # Autotuning can select different deterministic kernels in a fresh process.
        # The worker checks exact restoration before any resumed update.
        assert checkpoint["model"].keys() == resumed["model"].keys()
        assert all(torch.isfinite(value).all() for value in resumed["model"].values())
        assert torch.isfinite(torch.tensor(resumed["metrics"]["train_loss"]))
    assert resumed["epoch"] == 2
    assert same(checkpoint["scheduler"], resumed["scheduler"])
    assert same(checkpoint["resource_cost"], resumed["resource_cost"])
    assert same(checkpoint["rng"], resumed["rng"])
    assert resumed["config"]["precision"] == "bf16"
    assert resumed["config"]["imagenet_cache_validation"]
    print("DALI_SMOKE_PASSED", json.dumps({"model": model, "gpu": torch.cuda.get_device_name(),
          "batch_size": cfg.batch_size, "precision": cfg.precision, "scratch_staging": True,
          "cache_exact": True, "checkpoint_restore_exact": True,
          "cudnn_benchmark": autotune, "fresh_process_resume_bitwise_equal": same(checkpoint["model"], resumed["model"]),
          "epochs": 2, "train_images_per_epoch": 1000}), flush=True)
    assert resumed["config"]["imagenet_backend"] == "dali"


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_dali_fp32_training(images, tmp_path, model):
    cfg = settings(images, tmp_path, model, precision="fp32")
    cfg = replace(cfg, epochs=1)
    result = train.run(cfg, "fp32")
    assert result["epoch"] == 1
    assert torch.isfinite(torch.tensor(result["train_loss"]))


def test_imagenet_dali_randaugment_and_erasing(images, tmp_path):
    cfg = settings(images, tmp_path)

    def preview(rand, erase):
        train.seed_everything(cfg.seed)
        loader, _ = imagenet.loaders(replace(cfg, imagenet_randaugment=rand, imagenet_random_erasing=erase))
        for x, y in loader:
            assert x.shape == (512, 3, 224, 224)
            return x[:32].cpu(), y.cpu()

    basic, labels = preview("off", "off")
    augmented, augmented_labels = preview("on", "off")
    erased, erased_labels = preview("on", "on")
    assert torch.equal(labels, augmented_labels) and torch.equal(labels, erased_labels)
    assert not torch.equal(basic, augmented)
    changes = (augmented != erased).flatten(1).any(1)
    assert changes.any() and not changes.all()


@pytest.mark.parametrize("model", IMAGENET_CONFIGS)
def test_regular_dali_training_throughput_on_full_imagenet(tmp_path, monkeypatch, model):
    source = os.environ.get("CODEQ_IMAGENET_TEST_ROOT")
    if not source:
        pytest.skip("Set CODEQ_IMAGENET_TEST_ROOT for a bounded full-ImageNet throughput check")
    from copy import copy
    from torch.utils.data import DataLoader
    original = imagenet.loaders
    class Window:
        def __init__(self, loader): self.loader = loader; self.samples = 0
        def set_epoch(self, epoch): self.loader.set_epoch(epoch)
        def __len__(self): return min(64, len(self.loader))
        def __iter__(self):
            import itertools
            for x, y in itertools.islice(self.loader, len(self)):
                self.samples += len(y)
                yield x, y
    windows = []
    def loaders(cfg):
        training, validation = original(replace(cfg, imagenet_cache_validation=False))
        # Keep ImageFolder's transform available to the independent cache builder.
        subset = copy(validation.dataset)
        subset.samples = subset.samples[::50]
        subset.imgs = subset.samples
        subset.targets = [label for _, label in subset.samples]
        validation = DataLoader(subset,
                                batch_size=cfg.batch_size, num_workers=cfg.workers, pin_memory=True)
        if cfg.imagenet_cache_validation:
            from codeq.imagenet.validation_cache import cache_validation
            validation = cache_validation(validation, cfg.device)
        window = Window(training)
        windows.append(window)
        return window, validation
    monkeypatch.setattr(imagenet, "loaders", loaders)
    cfg = replace(IMAGENET_CONFIGS[model], epochs=1, warmup_epochs=0, pretrained=True,
                  data_dir=source, out_dir=str(tmp_path))
    result = train.run(cfg, "production_dali_throughput")
    timing = {key: result[key] for key in ("train_seconds", "evaluation_seconds", "epoch_seconds")}
    report = {"scope": "At most 64 real ImageNet training batches; validation stride 50; production DALI backend",
              "model": model, "gpu": torch.cuda.get_device_name(), "batch_size": cfg.batch_size,
              "train_images": windows[0].samples,
              "train_images_per_second": windows[0].samples/timing["train_seconds"], **timing,
              "run_dir": result["run_dir"]}
    print("PRODUCTION_DALI_THROUGHPUT", json.dumps(report), flush=True)
    target = os.environ.get("CODEQ_IMAGENET_TEST_REPORT")
    if target:
        Path(target).write_text(json.dumps(report, indent=2)+'\n')


def test_deit_all_randaugment_operations_and_extreme_posterization():
    import numpy as np
    from nvidia.dali import fn, pipeline_def
    from codeq.imagenet.augmentations import _rand_augment_suite
    source = np.arange(16*16*3, dtype=np.uint8).reshape(16, 16, 3)
    mean = (0.485, 0.456, 0.406)
    @pipeline_def
    def pipeline():
        image = fn.external_source(source=lambda: source, batch=False, layout="HWC").gpu()
        return tuple(op(image, magnitude_bin=10000, num_magnitude_bins=10001, shape=(16, 16))
                     for op in _rand_augment_suite(mean))
    pipe = pipeline(batch_size=512, num_threads=1, device_id=0, seed=42)
    results = [result.as_cpu().as_array() for result in pipe.run()]
    assert len(results) == 15
    assert all(result.shape == (512, 16, 16, 3) and result.dtype == np.uint8 for result in results)
    assert not results[4].any()  # timm's magnitude-10 posterization retains zero bits.
    assert np.array_equal(results[5][0], 255-source)  # zero solarization threshold.
    assert tuple(results[3][0, 0, 0]) == tuple(round(255*x) for x in mean)
