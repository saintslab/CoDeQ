"""Model metadata shared by construction, validation, and preprocessing.

Keep this module and the package initializer free of third-party imports so
sweep planning works before the training environment is installed.
Architecture attribution and implementation providers are noted per model;
custom implementations document their references in the model source.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    dataset: str
    backend: str
    architecture: str
    checkpoint: str | None = None
    primary_metric: str = "top1"

    @property
    def model_name(self):
        if self.backend == "timm" and self.checkpoint:
            return f"{self.architecture}.{self.checkpoint}"
        return self.architecture


MODELS = {
    # Devlin et al., BERT (NAACL 2019); Hugging Face BERT-base with a fresh QA head.
    "bert_base": ModelSpec("squad", "transformers", "bert-base-uncased",
                           "google-bert/bert-base-uncased", primary_metric="f1"),
    # He et al. (CVPR 2016); local CIFAR option-A implementation, see cifar.ResNet20.
    "resnet20": ModelSpec("cifar10", "custom", "codeq.models.cifar.ResNet20"),
    # TWN / Bayesian Bits VGG7-128; local implementation, see cifar.VGG7.
    "vgg7_hidden_bn": ModelSpec("cifar10", "custom", "codeq.models.cifar.VGG7"),
    # Qu et al., GETA (CVPR 2025); vendored CIFAR SimpleViT, see simple_vit.py.
    "simplevit": ModelSpec("cifar10", "custom", "codeq.models.simple_vit.simpleViT_cifar10"),
    # Touvron et al., DeiT (ICML 2021); timm implementation, non-distilled Tiny.
    # https://github.com/facebookresearch/deit/blob/7e160fe43f0252d17191b71cbb5826254114ea5b/models.py
    "deit_tiny": ModelSpec("imagenet", "timm", "deit_tiny_patch16_224", "fb_in1k"),
    # Dosovitskiy et al., ViT (ICLR 2021); timm S/16 with Google's AugReg weights.
    # Steiner et al., How to train your ViT? (TMLR 2022): ImageNet-21K -> 1K.
    # https://github.com/google-research/vision_transformer/blob/64801f1b3b367b3611cc27a3d45cc22870a36fb3/vit_jax/configs/models.py
    "vit_small": ModelSpec("imagenet", "timm", "vit_small_patch16_224", "augreg_in21k_ft_in1k"),
}


def get_model_spec(cfg):
    spec = MODELS.get(cfg.model)
    if spec is None or cfg.dataset != spec.dataset:
        raise ValueError(f"Unsupported model/dataset: {cfg.model}/{cfg.dataset}")
    if cfg.pretrained and spec.checkpoint is None:
        raise ValueError(f"Pretrained weights are not configured for {cfg.model}")
    return spec
