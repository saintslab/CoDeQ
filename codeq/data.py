from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from codeq.models.registry import get_model_spec

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NUM_CLASSES = {"cifar10": 10, "imagenet": 1000}


def cifar10(cfg):
    augment = [transforms.RandAugment(num_ops=2, magnitude=9)] if cfg.cifar10_randaugment else []
    normalize = [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    train = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
        *augment, *normalize,
    ])
    val = transforms.Compose(normalize)
    return (
        datasets.CIFAR10(cfg.data_dir, train=True, transform=train, download=True),
        datasets.CIFAR10(cfg.data_dir, train=False, transform=val, download=True),
    )


def imagenet_settings(cfg):
    from timm import get_pretrained_cfg
    from timm.data import resolve_data_config

    pretrained = get_pretrained_cfg(get_model_spec(cfg).model_name)
    return resolve_data_config({}, pretrained_cfg=pretrained.to_dict())


def imagenet(cfg):
    from timm.data import create_transform

    settings = imagenet_settings(cfg)
    train = create_transform(
        **settings, is_training=True, color_jitter=0.4,
        auto_augment="rand-m9-mstd0.5-inc1", re_prob=0.25, re_mode="pixel",
    )
    val = create_transform(**settings, is_training=False)
    root = Path(cfg.data_dir)
    return datasets.ImageFolder(root / "train", train), datasets.ImageFolder(root / "val", val)


def loaders(cfg):
    if cfg.dataset == "cifar10":
        train, val = cifar10(cfg)
    elif cfg.dataset == "imagenet":
        train, val = imagenet(cfg)
    else:
        raise ValueError(f"Unknown dataset {cfg.dataset}")
    if len(train.classes) != NUM_CLASSES[cfg.dataset] or train.class_to_idx != val.class_to_idx:
        raise ValueError("Dataset classes must match the model and use identical train/validation label mappings")
    pin = torch.cuda.is_available()
    prefetch = {"prefetch_factor": cfg.prefetch_factor} if cfg.workers else {}
    return (
        # Recreate workers each epoch so their RNG state is reproducible after checkpoint resume.
        DataLoader(train, cfg.batch_size, shuffle=True, num_workers=cfg.workers, pin_memory=pin, **prefetch),
        DataLoader(val, cfg.batch_size, shuffle=False, num_workers=cfg.workers, pin_memory=pin, **prefetch),
    )
