"""The retained paper variants, direct parameters and sigmoid P+U gradients."""
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch import nn

from codeq.config import BASE_CONFIGS, IMAGENET_CONFIGS, QUANTIZER_VARIANTS, Config, load_config, validate
from codeq.utils.experiments import save_json
from codeq.quantization import attach, make_weight_quantizer, sanity_check, weight_quantizer
from codeq.quantizers import PruneUniformQuantizer
from codeq.train import optimizer_for


@pytest.mark.parametrize("variant", QUANTIZER_VARIANTS)
@pytest.mark.parametrize("learn_bits", [False, True])
def test_preflight_checks_forward_backward_and_eval(variant, learn_bits):
    cfg = Config(quantizer_variant=variant, learn_bits=learn_bits)
    if learn_bits and variant == "magnitude_uniform_sigmoid":
        with pytest.raises(ValueError, match="fixed bits"):
            sanity_check(cfg)
    else:
        sanity_check(cfg)


def weights():
    return torch.cat((torch.linspace(-1, 1, 1001), torch.tensor([-20., 20.])))


@pytest.mark.parametrize("variant", QUANTIZER_VARIANTS)
def test_factory_initializes_directly_in_the_weight_dtype(variant):
    weight = weights().double()
    cfg = Config(quantizer_variant=variant, learn_bits=variant == "deadzone_clamped")
    quantizer = make_weight_quantizer(cfg, weight)
    assert quantizer.theta_dz.dtype == weight.dtype
    assert quantizer.theta_dz.item() == cfg.init_theta_dz
    if cfg.learn_bits:
        assert quantizer.theta_bit.item() == cfg.init_theta_bit


@pytest.mark.parametrize("path", sorted(
    path for path in (Path(__file__).parents[1] / "configs").rglob("*.json")
), ids=lambda path: path.stem)
def test_retained_recipes_directly_initialize_both_theta_coordinates(path):
    cfg = load_config(path)
    assert cfg.init_theta_dz == cfg.init_theta_bit == .995
    quantizer = make_weight_quantizer(cfg, weights())
    assert quantizer.theta_dz.item() == pytest.approx(.995)
    assert set(dict(quantizer.named_parameters())) == ({"theta_dz", "theta_bit"} if cfg.learn_bits else {"theta_dz"})
    if cfg.learn_bits:
        assert quantizer.theta_bit.item() == pytest.approx(.995)
        assert quantizer.continuous_bits().item() == pytest.approx(.995 * cfg.max_bits)
    else:
        assert quantizer.bits().item() == cfg.w_bits


@pytest.mark.parametrize("learn_bits", [False, True])
def test_bases_initialize_and_update_the_paper_coordinates_directly(learn_bits, tmp_path):
    for cfg in (*BASE_CONFIGS.values(), *IMAGENET_CONFIGS.values()):
        assert cfg.init_theta_dz == cfg.init_theta_bit == 0.995
    cfg = replace(BASE_CONFIGS["resnet20"], learn_bits=learn_bits, momentum=0.)
    validate(cfg)
    path = tmp_path / "config.json"
    save_json(path, asdict(cfg))
    assert load_config(path) == cfg
    model = nn.Linear(1003, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(weights().reshape_as(model.weight))
    attach(model, cfg)
    q = weight_quantizer(model)
    assert set(dict(q.named_parameters())) == ({"theta_dz", "theta_bit"} if learn_bits else {"theta_dz"})
    assert q.theta_dz.item() == pytest.approx(.995)
    if learn_bits:
        assert q.theta_bit.item() == pytest.approx(.995)
        assert q.continuous_bits().item() == pytest.approx(7.96)
    else:
        assert q.bits().item() == 4

    optimizer = optimizer_for(model, cfg)
    loss = model.weight.square().mean() + .01 * q.theta_dz * q.continuous_bits()
    loss.backward()
    for parameter in q.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad) and parameter.grad != 0
    optimizer.step()
    assert q.theta_dz.item() != pytest.approx(.995)
    for parameter in q.parameters():
        parameter.grad = torch.full_like(parameter, 1e6)
    optimizer.step()
    assert q.theta_dz.item() == 0
    if learn_bits:
        assert q.theta_bit.item() == cfg.min_bits / cfg.max_bits


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("temperature", [5., 20., 50.])
def test_prune_uniform_sigmoid_mask_gradients(bits, temperature):
    weight = torch.tensor(
        [-2., -1.2, -0.55, -0.48, -0.1, 0., 0.48, 0.5, 0.51, 0.9, 2.],
        dtype=torch.float64, requires_grad=True,
    )
    cfg = Config(quantizer_variant="magnitude_uniform_sigmoid", w_bits=bits,
                 prune_uniform_temperature=temperature,
                 bop_cost_lambda=10, bop_cost_density="retained_span")
    validate(cfg)
    quantizer = make_weight_quantizer(cfg, weight)
    assert type(quantizer) is PruneUniformQuantizer
    assert PruneUniformQuantizer.__bases__ == (nn.Module,)
    with torch.no_grad():
        quantizer.theta_dz.fill_(0.75)
        radius = quantizer.statistic(weight)
        margin = weight.abs() - radius * (1 - quantizer.theta_dz)
        keep = margin > 0
        levels = 2 ** (bits - 1) - 1
        step = radius / levels
        uniform = (weight / step).round().clamp(-levels, levels) * step
        expected_forward = uniform.masked_fill(~keep, 0)
        torch.testing.assert_close(quantizer(weight), expected_forward, atol=0, rtol=0)

    output = quantizer(weight)
    torch.testing.assert_close(output, expected_forward, atol=0, rtol=0)
    upstream = torch.linspace(-0.5, 1.5, len(weight), dtype=weight.dtype)
    weight_grad, retained_grad = torch.autograd.grad(
        output, (weight, quantizer.theta_dz), grad_outputs=upstream,
    )
    sign = weight.detach().sign()
    width = radius / temperature
    soft = (margin / width).sigmoid()
    mask_grad = upstream * uniform * soft * (1 - soft) / width
    expected_weight = upstream * keep + mask_grad * sign
    expected_retained = radius * mask_grad.sum()
    torch.testing.assert_close(weight_grad, expected_weight)
    torch.testing.assert_close(retained_grad, expected_retained)


@pytest.mark.parametrize("temperature", [0., -1., float("nan"), float("inf")])
def test_prune_uniform_temperature_requires_a_finite_positive_value(temperature):
    with pytest.raises(ValueError, match="prune_uniform_temperature"):
        validate(replace(Config(), prune_uniform_temperature=temperature))
    with pytest.raises(ValueError, match="temperature"):
        PruneUniformQuantizer(temperature=temperature)
