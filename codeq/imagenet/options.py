"""Validation for the opt-in ImageNet input options; no training dependencies."""
from pathlib import Path


def validate_options(cfg):
    if cfg.dataset != "imagenet":
        raise ValueError("ImageNet input options require dataset=imagenet")
    if cfg.imagenet_backend not in ("", "pytorch", "dali"):
        raise ValueError("imagenet_backend must be empty, pytorch, or dali")
    if not cfg.imagenet_backend:
        raise ValueError("ImageNet input options require the separate ImageNet pipeline")
    if cfg.cuda_prefetch and not cfg.device.startswith("cuda"):
        raise ValueError("cuda_prefetch requires a CUDA device")
    augmentation = (cfg.imagenet_randaugment, cfg.imagenet_random_erasing)
    if any(value not in ("auto", "on", "off") for value in augmentation):
        raise ValueError("ImageNet augmentation options must be auto, on, or off")
    if cfg.imagenet_backend == "dali":
        if not cfg.device.startswith("cuda"):
            raise ValueError("DALI requires a CUDA device")
        if cfg.cuda_prefetch:
            raise ValueError("DALI already loads onto the GPU; cuda_prefetch is only for the PyTorch backend")
    if cfg.imagenet_scratch_dir and not Path(cfg.imagenet_scratch_dir).is_absolute():
        raise ValueError("imagenet_scratch_dir must be an absolute node-local directory")
