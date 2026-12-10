"""Opt-in ImageNet inputs. Regular/CIFAR training never imports this package."""
from .runtime import runtime_context


def loaders(cfg):
    from .data import loaders as build_loaders

    return build_loaders(cfg)
