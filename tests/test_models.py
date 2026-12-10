from dataclasses import asdict, replace

import pytest
import torch

from codeq import train
from codeq.config import BASE_CONFIGS, Config, config_from_dict


@pytest.mark.parametrize("name,value", [("cifar10_geta_preprocessing", True), ("mixup", .8), ("cutmix", 1.)])
def test_removed_augmentation_options_are_rejected(name, value):
    with pytest.raises(ValueError, match="Unknown config fields"):
        config_from_dict(asdict(Config()) | {name: value})


@pytest.mark.parametrize("enabled", [False, True])
def test_cifar10_randaugment_preserves_normalization_and_evaluation(enabled, monkeypatch):
    from PIL import Image, ImageOps
    from torchvision.transforms import RandAugment

    calls = []

    def augment(self, image):
        calls.append(image)
        return ImageOps.invert(image)

    monkeypatch.setattr(RandAugment, "forward", augment)
    monkeypatch.setattr(train.data.datasets, "CIFAR10", lambda root, train, transform, download: transform)
    cfg = Config(cifar10_randaugment=enabled)
    training, evaluation = train.data.cifar10(cfg)
    image = Image.new("RGB", (32, 32), (128, 96, 64))
    actual, validation = training(image), evaluation(image)
    expected_calls = int(enabled)
    assert len(calls) == expected_calls
    assert actual.shape == validation.shape == (3, 32, 32)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    pixels = torch.tensor([128, 96, 64]) / 255
    expected = ((1 - pixels if expected_calls else pixels) - torch.tensor(mean)) / torch.tensor(std)
    torch.testing.assert_close(actual[:, 16, 16], expected)
    torch.testing.assert_close(validation[:, 0, 0], (pixels - torch.tensor(mean)) / torch.tensor(std))


@pytest.mark.parametrize("model,mean,std", [
    ("deit_tiny", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ("vit_small", (0.5,) * 3, (0.5,) * 3),
])
def test_imagenet_transformers_use_checkpoint_preprocessing(model, mean, std, monkeypatch):
    from PIL import Image
    from torchvision.transforms import InterpolationMode

    monkeypatch.setattr(train.data.datasets, "ImageFolder", lambda root, transform: transform)
    augmentation, evaluation = train.data.imagenet(BASE_CONFIGS[model])
    image = Image.new("RGB", (320, 280), (128, 96, 64))
    actual = evaluation(image)
    expected = (torch.tensor([128, 96, 64]) / 255 - torch.tensor(mean)) / torch.tensor(std)
    assert actual.shape == augmentation(image).shape == (3, 224, 224)
    torch.testing.assert_close(actual[:, 0, 0], expected)
    assert evaluation.transforms[0].size == 248
    assert evaluation.transforms[0].interpolation == InterpolationMode.BICUBIC


def test_model_registration_drives_validation_factory_and_preprocessing(monkeypatch):
    from PIL import Image
    from codeq.utils.experiments import validate
    from codeq.models.registry import MODELS

    monkeypatch.setitem(MODELS, "registered_vit", MODELS["deit_tiny"])
    cfg = replace(BASE_CONFIGS["deit_tiny"], model="registered_vit", pretrained=False)
    validate(replace(cfg, pretrained=True))
    with pytest.raises(ValueError, match="Unsupported model/dataset"):
        validate(replace(cfg, dataset="cifar10"))
    model = train.models.build(cfg).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 1000)
    monkeypatch.setattr(train.data.datasets, "ImageFolder", lambda root, transform: transform)
    _, transform = train.data.imagenet(cfg)
    output = transform(Image.new("RGB", (256, 256)))
    expected = -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(output[:, 0, 0], expected)


def test_imagenet_randaugment_supports_zero_bit_posterization(monkeypatch):
    from PIL import Image

    monkeypatch.setattr(train.data.datasets, "ImageFolder", lambda root, transform: transform)
    augmentation, _ = train.data.imagenet(BASE_CONFIGS["deit_tiny"])
    operation = next(op for transform in augmentation.transforms
                     for op in getattr(transform, "ops", []) if op.name == "PosterizeIncreasing")
    operation.prob, operation.magnitude, operation.magnitude_std = 1.0, 10, 0
    image = Image.new("RGB", (32, 32), (255, 128, 64))
    assert operation(image).getextrema() == ((0, 0),) * 3


def test_vit_tokens_and_positions_do_not_receive_weight_decay():
    from codeq import models, quantization

    cfg = replace(BASE_CONFIGS["deit_tiny"], pretrained=False)
    model = models.build(cfg)
    quantization.attach(model, cfg)
    groups = {group["name"]: group for group in quantization.param_groups(model, cfg)}
    excluded = {id(parameter) for parameter in groups["no_decay"]["params"]}
    assert id(model.cls_token) in excluded and id(model.pos_embed) in excluded
    assert id(model.blocks[0].attn.qkv.parametrizations.weight.original) not in excluded
    assert groups["no_decay"]["weight_decay"] == 0
    assert groups["decay"]["weight_decay"] == cfg.weight_decay


def test_lsq_scales_are_optimized_without_weight_decay():
    from codeq import quantization

    cfg = Config(method="dense", act_bits=4, input_act_bits=8, act_quantizer="lsq", act_signed="signed")
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 10))
    quantization.attach(model, cfg)
    groups = {group["name"]: group for group in quantization.param_groups(model, cfg)}
    scales = {id(module.act_quant.scale) for _, module in quantization.layers(model)}
    assert {id(parameter) for parameter in groups["act"]["params"]} == scales
    assert groups["act"]["lr"] == cfg.lr and groups["act"]["weight_decay"] == 0
    assert not scales.intersection(id(parameter) for parameter in groups["decay"]["params"])
    quantization.initialize_activations(model, torch.randn(2, 3))
    before = model[0].act_quant.scale.detach().clone()
    optimizer = train.optimizer_for(model, cfg)
    with torch.no_grad():
        model[0].weight.fill_(1)
        model[0].bias.zero_()
    model[0](torch.full((2, 3), 100.)).square().mean().backward()
    optimizer.step()
    assert not torch.equal(model[0].act_quant.scale, before)


def test_lsq_initialization_preserves_normalization_state_and_training_modes():
    from codeq import quantization

    cfg = Config(method="dense", input_act_bits=8, act_bits=4, act_quantizer="lsq")
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.ReLU(), torch.nn.Linear(4, 10))
    model[3].eval()
    with torch.no_grad():
        model[0].weight.fill_(1)
        model[0].bias.zero_()
    quantization.attach(model, cfg)
    modes = [module.training for module in model.modules()]
    buffers = {name: value.clone() for name, value in model[1].named_buffers()}
    x = torch.ones(8, 3)
    x[0].neg_()
    quantization.initialize_activations(model, x)
    assert [module.training for module in model.modules()] == modes
    assert all(torch.equal(value, buffers[name]) for name, value in model[1].named_buffers())
    assert bool(model[0].act_quant.initialized) and bool(model[3].act_quant.initialized)
    assert model[0].act_quant.qmin < 0 and model[3].act_quant.qmin == 0


def test_imagenet_rejects_misaligned_labels(tmp_path, monkeypatch):
    for split, classes in [("train", ["a", "b"]), ("val", ["a", "c"])]:
        for name in classes:
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            (folder / "image.JPEG").touch()
    monkeypatch.setitem(train.data.NUM_CLASSES, "imagenet", 2)
    with pytest.raises(ValueError, match="label mappings"):
        train.data.loaders(Config(model="deit_tiny", dataset="imagenet", data_dir=str(tmp_path)))
