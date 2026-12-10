import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from codeq import quantization
from codeq.utils import metrics
from codeq.config import Config, validate
from codeq.resource_cost import SparseBOPCost
from codeq.train import optimizer_for


class ReuseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = nn.Conv2d(2, 2, 1, bias=False)
        self.low = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            for module in (self.high, self.low):
                module.weight.copy_(torch.tensor([-.8, -.3, .4, 1.]).reshape(2, 2, 1, 1))

    def forward(self, x):
        return self.high(x).mean((2, 3)) + self.low(nn.functional.avg_pool2d(x, 2)).mean((2, 3))


def setup(**overrides):
    cfg = replace(Config(learn_bits=True, init_theta_bit=.5, init_theta_dz=.5, bop_cost_lambda=1.), **overrides)
    model = ReuseNet().double()
    quantization.attach(model, cfg)
    tracker = metrics.tracker(model, torch.ones(2, 2, 8, 8, dtype=torch.float64))
    return cfg, model, tracker, SparseBOPCost(tracker, cfg)


def test_weight_reuse_weights_the_bit_gradient():
    _, _, _, cost = setup()
    quantizers = [q for _, q in cost.bindings]
    gradients = torch.autograd.grad(cost(), [q.theta_bit for q in quantizers])
    assert cost.macs.tolist() == [512., 128.]
    assert gradients[0] / gradients[1] == pytest.approx(4.)
    assert all(float(gradient) > 0 for gradient in gradients)


@pytest.mark.parametrize("density", ["empirical", "retained_span"])
def test_prune_uniform_cost_preserves_retained_fraction_gradients(density):
    cfg, model, tracker, cost = setup(quantizer_variant="magnitude_uniform_sigmoid", learn_bits=False,
                                     bop_cost_density=density)
    quantizers = [q for _, q in cost.bindings]
    assert all(quantization.retained_fraction(q) is q.theta_dz for q in quantizers)
    assert all(metrics.measure(model, tracker)["layers"][name]["retained_fraction"] == .5
               for name in ("high", "low"))
    gradients = torch.autograd.grad(cost(), [q.theta_dz for q in quantizers])
    assert all(torch.isfinite(gradient) and gradient > 0 for gradient in gradients)
    continuous = SparseBOPCost(tracker, replace(cfg, bop_cost_continuous_bits=True))
    torch.testing.assert_close(continuous(), cost())


def test_active_density_reduces_marginal_bit_price():
    _, model, _, cost = setup()
    # Increase only the second threshold, keeping its weights and geometry fixed.
    low = quantization.weight_quantizer(model.low)
    with torch.no_grad():
        low.theta_dz.fill_(.2)
    gradients = torch.autograd.grad(cost(), [q.theta_bit for _, q in cost.bindings])
    # Equal density would give a ratio of four from spatial reuse alone.
    assert float(gradients[0] / gradients[1]) > 4.


@pytest.mark.parametrize("learn", [False, True])
def test_cold_density_matches_reported_hard_bops(learn):
    _, model, tracker, cost = setup(bop_cost_temperature=1e-3, learn_bits=learn)
    assert float(cost().detach()) == pytest.approx(metrics.measure(model, tracker)["bops"] / 100, abs=1e-9)


def test_depthwise_convolution_counts_one_kernel_per_output_channel():
    cfg = Config(bop_cost_lambda=1.)
    depthwise = nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
    model = nn.Sequential(nn.Conv2d(3, 4, 1), depthwise, nn.Conv2d(4, 8, 1))
    quantization.attach(model, cfg)
    tracker = metrics.tracker(model, torch.randn(2, 3, 8, 8))
    cost = SparseBOPCost(tracker, cfg)
    macs = {module: count.item() for (module, _), count in zip(cost.bindings, cost.macs)}
    assert macs[depthwise] == 2 * 4 * 8 * 8 * 3 * 3


def test_activation_precision_enters_the_same_bop_normalization():
    _, _, _, a32 = setup()
    _, _, _, a8 = setup(input_act_bits=8, act_bits=8)
    assert float(a8().detach()) == pytest.approx(float(a32().detach()) / 4.)


@pytest.mark.parametrize("detach", [False, True])
def test_density_gradient_policy_preserves_control_feedback(detach):
    _, model, _, cost = setup(bop_cost_detach_weights=detach)
    q = quantization.weight_quantizer(model.high)
    parameters = [model.high.parametrizations.weight.original, q.theta_dz, q.theta_bit]
    weight, threshold, bits = torch.autograd.grad(cost(), parameters, allow_unused=True)
    assert float(threshold) > 0 and float(bits) > 0
    assert (weight is None) == detach
    if weight is not None:
        assert bool(torch.isfinite(weight).all()) and float(weight.abs().sum()) > 0


def test_bandwidth_is_fixed_and_restorable():
    _, model, _, cost = setup()
    saved = {name: tensor.clone() for name, tensor in cost.state_dict().items()}
    with torch.no_grad():
        model.high.parametrizations.weight.original.mul_(.2)
    cost()
    assert torch.equal(cost.temperatures, saved["temperatures"])
    restored = SparseBOPCost(metrics.tracker(model, torch.ones(2, 2, 8, 8, dtype=torch.float64)), Config())
    assert not torch.equal(restored.temperatures, saved["temperatures"])
    restored.load_state_dict(saved)
    assert torch.equal(restored.temperatures, cost.temperatures)
    torch.testing.assert_close(restored(), cost(), rtol=0, atol=0)


def test_resource_objective_has_no_compression_decay_or_duplicate_parameters():
    cfg, model, _, cost = setup()
    optimizer = optimizer_for(model, cfg)
    assert all(group["weight_decay"] == 0 for group in optimizer.param_groups if group["name"] in ("dz", "bit"))
    assert not list(cost.parameters())


def test_stopped_weights_preserve_forward_and_compression_gradients():
    _, _, _, ordinary = setup()
    _, _, _, stopped = setup(bop_cost_detach_weights=True)
    torch.testing.assert_close(ordinary(), stopped(), rtol=0, atol=0)
    for cost in (ordinary, stopped):
        parameters = [p for _, q in cost.bindings for p in (q.theta_dz, q.theta_bit)]
        gradients = torch.autograd.grad(cost(), parameters)
        if cost is ordinary:
            expected = gradients
        else:
            for a, b in zip(expected, gradients):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_retained_span_cost_and_precision_gradient_match_formula():
    _, model, _, cost = setup(bop_cost_density="retained_span")
    expected = (cost.macs * cost.activation_bits * 4 * .5).sum() / cost.reference_bops
    torch.testing.assert_close(cost(), expected)
    quantizers = [q for _, q in cost.bindings]
    weights = [module.parametrizations.weight.original for module, _ in cost.bindings]
    gradients = torch.autograd.grad(cost(), [*weights, *(q.theta_bit for q in quantizers), *(q.theta_dz for q in quantizers)], allow_unused=True)
    assert all(g is None for g in gradients[:2])
    for index, gradient in enumerate(gradients[2:4]):
        torch.testing.assert_close(gradient, cost.macs[index] * cost.activation_bits[index] * .5 * 8 / cost.reference_bops)
    assert all(float(g) > 0 for g in gradients[4:])
    before = cost().detach().clone()
    with torch.no_grad():
        for weight in weights:
            weight.mul_(3)
    torch.testing.assert_close(cost(), before, rtol=0, atol=0)


def test_continuous_resource_precision_prices_fractional_bits():
    cfg, model, tracker, cost = setup(quantizer_variant="deadzone_clamped",
                                      bop_cost_density="retained_span", bop_cost_continuous_bits=True)
    validate(cfg)
    with torch.no_grad():
        for _, quantizer in cost.bindings:
            quantizer.theta_bit.fill_(4.25 / 8)
    quantizer = quantization.weight_quantizer(model.high)
    assert quantizer.bits().item() == 4
    rounded = SparseBOPCost(tracker, replace(cfg, bop_cost_continuous_bits=False))
    torch.testing.assert_close(cost(), rounded() * (4.25 / 4))
    retained, bits = torch.autograd.grad(cost(), (quantizer.theta_dz, quantizer.theta_bit))
    coefficient = cost.macs[0] * cost.activation_bits[0] / cost.reference_bops
    torch.testing.assert_close(retained, coefficient * 4.25)
    torch.testing.assert_close(bits, coefficient * quantizer.theta_dz * 8)


@pytest.mark.parametrize("direction,expected", [(1., .25), (-1., 1.)])
def test_shared_optimizer_projects_precision_and_allows_return(direction, expected):
    cfg, model, _, cost = setup(bit_lr=1., momentum=0.)
    optimizer = optimizer_for(model, cfg)
    q = quantization.weight_quantizer(model.high)
    q.theta_bit.grad = torch.full_like(q.theta_bit, direction * 100)
    optimizer.step()
    assert float(q.theta_bit.detach()) == expected
    q.theta_bit.grad = torch.full_like(q.theta_bit, -direction * .1)
    optimizer.step()
    assert .25 < float(q.theta_bit.detach()) < 1


@pytest.mark.parametrize("density", ["empirical", "retained_span"])
def test_resource_cost_trains_both_thetas_without_weight_gradient(density):
    cfg, model, _, cost = setup(quantizer_variant="deadzone_clamped",
                                bop_cost_density=density, bop_cost_detach_weights=True, dz_lr=1., bit_lr=1., momentum=0.)
    validate(cfg)
    q = quantization.weight_quantizer(model.high)
    weight = model.high.parametrizations.weight.original
    gradients = torch.autograd.grad(cost(), [weight, q.theta_dz, q.theta_bit], allow_unused=True)
    assert gradients[0] is None
    assert float(gradients[1]) > 0 and float(gradients[2]) > 0
    optimizer = optimizer_for(model, cfg)
    q.theta_dz.grad = torch.full_like(q.theta_dz, 100.)
    q.theta_bit.grad = torch.full_like(q.theta_bit, 100.)
    optimizer.step()
    assert float(q.theta_dz.detach()) == 0
    assert float(q.theta_bit.detach()) == .25
    assert bool(torch.isfinite(model(torch.ones(2,2,8,8,dtype=torch.float64))).all())


@pytest.mark.parametrize("beta", [2., 2.6, 3.5, 7.5, 8.])
def test_adjacent_backward_preserves_weight_and_threshold_gradients_and_uses_neighboring_grids(beta):
    cfg, model, _, cost = setup(init_theta_bit=beta / 8)
    reference = quantization.weight_quantizer(model.high)
    weight = torch.linspace(-1.2, 1., 101, dtype=torch.float64, requires_grad=True)
    adjacent = quantization.make_weight_quantizer(replace(cfg, bit_backward="adjacent"), weight)
    adjacent.load_state_dict(reference.state_dict())
    upstream = torch.linspace(-.4, 1., len(weight), dtype=weight.dtype)
    output, target = adjacent(weight), reference(weight)
    assert torch.equal(output, target)
    w, dz, bit = torch.autograd.grad((output * upstream).sum(), (weight, adjacent.theta_dz, adjacent.theta_bit))
    ref_w, ref_dz = torch.autograd.grad((target * upstream).sum(), (weight, reference.theta_dz))
    assert torch.equal(w, ref_w) and torch.equal(dz, ref_dz)
    radius = torch.quantile(weight.detach().abs(), .99)
    deadzone = 2 * radius * (1 - reference.theta_dz)
    lower = min(math.floor(beta), 7)
    grids = [reference._on_grid(weight, radius, deadzone, weight.new_tensor(k)) for k in (lower, lower + 1)]
    torch.testing.assert_close(bit, 8 * (upstream * (grids[1] - grids[0])).sum())
    original_gradient, = torch.autograd.grad(cost(), reference.theta_bit)
    reference.bit_backward = "adjacent"
    new_gradient, = torch.autograd.grad(cost(), reference.theta_bit)
    assert torch.equal(new_gradient, original_gradient)


@pytest.mark.parametrize("settings", [
    {"bop_cost_lambda": -1.}, {"bop_cost_temperature": 0.},
    {"bop_cost_lambda": 1., "dz_weight_decay": .04},
    {"bop_cost_lambda": 1., "method": "dense"},
    {"bop_cost_density": "unknown"},
])
def test_invalid_cost_configurations_fail_before_training(settings):
    with pytest.raises(ValueError):
        validate(replace(Config(), **settings))


def test_retained_span_has_no_empirical_bandwidth_state(monkeypatch):
    monkeypatch.setattr("codeq.resource_cost.p99", lambda _: pytest.fail("retained_span initialized empirical bandwidths"))
    _, _, _, cost = setup(bop_cost_density="retained_span")
    assert "temperatures" not in cost.state_dict()
    assert torch.isfinite(cost())
