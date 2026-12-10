"""Shared model factory; training libraries are imported only when building."""
from importlib import import_module

from codeq.models.registry import get_model_spec


def build(cfg):
    spec = get_model_spec(cfg)
    if spec.backend == "transformers":
        from llm.models import build as build_bert

        return build_bert(cfg)
    if spec.backend == "custom":
        module, constructor = spec.architecture.rsplit(".", 1)
        return getattr(import_module(module), constructor)()
    if spec.backend == "timm":
        import timm
        from codeq.data import NUM_CLASSES

        return timm.create_model(spec.model_name, pretrained=cfg.pretrained,
                                 drop_path_rate=cfg.drop_path, num_classes=NUM_CLASSES[spec.dataset])
    raise ValueError(f"Unknown model backend {spec.backend}")
