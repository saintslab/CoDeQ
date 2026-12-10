"""Opt-in ImageNet preprocessing and backend selection.

The original loader supplies the validation transform. Training overrides,
GPU prefetch, scratch staging and validation caching are explicit options.
"""
from dataclasses import replace


def imagenet_augmentations(cfg):
    return cfg.imagenet_randaugment != "off", cfg.imagenet_random_erasing != "off"


def datasets(cfg):
    from timm.data import create_transform
    from codeq import data

    training, validation = data.imagenet(cfg)
    # Preserve the original transforms unless an input override needs rebuilding.
    if not cfg.cuda_prefetch and (cfg.imagenet_randaugment, cfg.imagenet_random_erasing) == ("auto", "auto"):
        return training, validation
    randaugment, erase = imagenet_augmentations(cfg)
    training.transform = create_transform(
        **data.imagenet_settings(cfg), is_training=True, color_jitter=0.4,
        auto_augment="rand-m9-mstd0.5-inc1" if randaugment else None,
        re_prob=0.25 if erase else 0., re_mode="pixel", use_prefetcher=cfg.cuda_prefetch)
    return training, validation


def loaders(cfg):
    import torch
    from torch.utils.data import DataLoader
    from codeq import data

    if cfg.imagenet_scratch_dir:
        from .staging import stage

        destination = stage(cfg.data_dir, cfg.imagenet_scratch_dir, workers=max(1, cfg.workers))
        cfg = replace(cfg, data_dir=str(destination))
    training, validation = datasets(cfg)
    if len(training.classes) != data.NUM_CLASSES[cfg.dataset] or training.class_to_idx != validation.class_to_idx:
        raise ValueError("ImageNet requires 1000 classes and matching train/validation label mappings")
    prefetch = {"prefetch_factor": cfg.prefetch_factor} if cfg.workers else {}
    pin = torch.cuda.is_available()
    validation = DataLoader(validation, cfg.batch_size, shuffle=False, num_workers=cfg.workers,
                            pin_memory=pin, **prefetch)
    if cfg.imagenet_backend == "dali":
        from .dali import DaliTrainLoader

        training = DaliTrainLoader(cfg, training.samples)
    else:
        collate = {}
        if cfg.cuda_prefetch:
            from timm.data.loader import fast_collate

            collate = {"collate_fn": fast_collate}
        training = DataLoader(training, cfg.batch_size, shuffle=True, num_workers=cfg.workers,
            pin_memory=pin, **prefetch, **collate)
        if cfg.cuda_prefetch:
            from timm.data.loader import PrefetchLoader

            _, erase = imagenet_augmentations(cfg)
            stats = data.imagenet_settings(cfg)
            training = PrefetchLoader(training, mean=stats["mean"], std=stats["std"],
                device=torch.device(cfg.device), img_dtype=torch.float32,
                re_prob=0.25 if erase else 0., re_mode="pixel")
    if cfg.imagenet_cache_validation:
        from .validation_cache import cache_validation

        validation = cache_validation(validation, cfg.device)
    return training, validation
