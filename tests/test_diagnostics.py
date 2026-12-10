import json
from dataclasses import replace
from statistics import mean

import pytest
import torch
from torch import nn

from codeq import quantization
from codeq.config import Config, validate
from codeq.utils.diagnostics import reachable_values, weight_diagnostics


def quantized_layer(variant="magnitude_uniform_sigmoid", bits=4):
    model = nn.Sequential(nn.Linear(7, 1, bias=False)).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1., -.72, -.01, 0., .01, .72, 1.]]))
    quantization.attach(model, Config(quantizer_variant=variant, w_bits=bits))
    return model, quantization.weight_quantizer(model[0])


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("fraction", [0., .15, .3, .5, .7, 1.])
def test_reachability_matches_uniform_cell_geometry_and_keeps_clipped_tails(bits, fraction):
    _, q = quantized_layer(bits=bits)
    radius = torch.tensor(1., dtype=torch.float64)
    values = reachable_values(q, radius, fraction * radius, bits)
    levels = 2 ** (bits - 1) - 1
    # Every nonfinal cell has a nonempty intersection with inputs above tau
    # iff its upper boundary exceeds tau. The clipped final cell is unbounded.
    expected = 1 + sum((j + .5) / levels > fraction for j in range(1, levels))
    assert len(values) == 2 * expected
    assert float(values.abs().max()) == 1.


@pytest.mark.parametrize("bits", [4, 8])
def test_codeq_preserves_all_nonzero_levels_at_large_cutoffs(bits):
    _, q = quantized_layer("deadzone_clamped", bits)
    radius = torch.tensor(1., dtype=torch.float64)
    values = reachable_values(q, radius, .9 * radius, bits)
    assert len(values) == 2 ** bits - 2


def test_rounding_zeros_and_unoccupied_levels_are_distinct_and_mse_uses_actual_nnz():
    model, q = quantized_layer()
    with torch.no_grad():
        q.theta_dz.fill_(1.)  # Only the exact latent zero is explicitly pruned.
    result = weight_diagnostics(model)
    layer = result["layers"]["0"]
    assert layer["threshold_zero_count"] == 1
    assert layer["extra_zero_count"] == 2
    assert layer["zero_count"] == 3
    assert layer["reachable_nonzero_levels"] == 14
    assert layer["used_nonzero_levels"] == 4
    assert layer["missing_nonzero_levels"] == 0
    assert layer["unoccupied_reachable_nonzero_levels"] == 10
    original = model[0].parametrizations.weight.original.detach()
    reconstructed = model[0].weight.detach()
    nnz = reconstructed != 0
    assert result["nonzero_weight_error"]["count"] == 4
    assert result["nonzero_weight_error"]["mse"] == pytest.approx(float((reconstructed[nnz] - original[nnz]).square().mean()))


def test_errors_pool_weights_and_keep_empty_supports_undefined():
    model = nn.Sequential(nn.Linear(7, 1, bias=False), nn.Linear(1, 1, bias=False)).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1., -.72, -.01, 0., .01, .72, 1.]]))
        model[1].weight.zero_()
    quantization.attach(model, Config(quantizer_variant="magnitude_uniform_sigmoid"))
    result = weight_diagnostics(model)
    empty = result["layers"]["1"]
    assert empty["nonzero_weight_error"]["mse"] is None
    assert empty["nonzero_weight_error"]["normalized_mse"] is None
    layers = list(result["layers"].values())
    expected = sum(l["all_weight_error"]["squared_error"] for l in layers) / 8
    assert result["all_weight_error"]["mse"] == pytest.approx(expected)
    assert result["mean_used_nonzero_levels"] == mean(l["used_nonzero_levels"] for l in layers)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("settings", [{"method": "dense"},
                                      {"learn_bits": True}])
def test_unsupported_diagnostic_settings_fail_before_training(settings):
    with pytest.raises(ValueError, match="Quantization diagnostics"):
        validate(replace(Config(quantization_diagnostics=True, quantizer_variant="deadzone_clamped"), **settings))
