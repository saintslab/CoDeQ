import math

import pytest
import torch

from codeq.quantization import p99, upper_tail_values
from codeq.quantizers import ActivationQuantizer, DeadZoneQuantizer, LSQActivationQuantizer


def weights(seed=0, shape=(64, 32, 3, 3)):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 0.1


@pytest.mark.parametrize("learn_bits", [False, True])
@pytest.mark.parametrize("retained", [0., .3, .8, .995, 1.])
def test_dead_zone_matches_its_reconstruction_grid(learn_bits, retained):
    w = weights().double()
    q = DeadZoneQuantizer(learn_bits=learn_bits, init_theta_dz=retained, init_theta_bit=4 / 8).double()
    radius = torch.quantile(w.abs(), .99)
    threshold = radius * (1 - q.theta_dz)
    step = (radius - threshold) / 6.5 + 1e-8
    shift = threshold - step / 2
    codes = ((w.abs() - shift).clamp_min(0) / step).round().clamp(0, 7)
    expected = w.sign() * (step * codes + shift * codes.sign())
    torch.testing.assert_close(q(w), expected, rtol=0, atol=0)


def test_dead_zone_equal_to_step_is_the_uniform_quantizer():
    w = weights()
    q = DeadZoneQuantizer(bits=4, init_theta_dz=1 - 1 / 14)
    step = p99(w) / 7
    expected = (w / step).round().clamp(-7, 7) * step
    torch.testing.assert_close(q(w), expected, atol=1e-6, rtol=1e-5)


def test_dead_zone_zeros_inside_the_bin_and_has_uniform_nonzero_spacing():
    w = weights()
    q = DeadZoneQuantizer(bits=4, init_theta_dz=.7)
    threshold = p99(w) * (1 - q.theta_dz)
    out = q(w).detach()
    assert torch.all(out[w.abs() < threshold] == 0)
    assert torch.all(out[w.abs() > threshold + 1e-6] != 0)
    magnitudes = out[out != 0].abs().unique()
    assert len(magnitudes) <= 7
    gaps = magnitudes.diff()
    torch.testing.assert_close(gaps, gaps[0].expand_as(gaps), rtol=1e-4, atol=1e-8)


def test_analytic_surrogates_match_the_weight_and_theta_derivatives():
    w = torch.linspace(-1.4, 1.4, 101, dtype=torch.float64, requires_grad=True)
    q = DeadZoneQuantizer(learn_bits=True, init_theta_dz=.6, init_theta_bit=4 / 8).double()
    upstream = torch.linspace(-.5, 1., len(w), dtype=w.dtype)
    output = q(w)
    actual = torch.autograd.grad((output * upstream).sum(), (w, q.theta_dz, q.theta_bit))
    with torch.no_grad():
        radius, levels = p99(w), 7
        step = radius * q.theta_dz / (levels - .5) + 1e-8
        shift = radius * (1 - q.theta_dz) - step / 2
        unrounded = w.sign() * (w.abs() - shift).clamp_min(0) / step
        codes = unrounded.round().clamp(-levels, levels)
        dz_step = radius / (levels - .5)
        bit_step = -radius * q.theta_dz * (levels + 1) * math.log(2) * q.max_bits / (levels - .5)**2
        expected_dz = dz_step * (codes - unrounded) + (-radius - dz_step / 2) * (codes.sign() - w.sign())
        expected_bit = bit_step * (codes - unrounded) - bit_step / 2 * (codes.sign() - w.sign())
    torch.testing.assert_close(actual[0], upstream * w.detach().sign().square())
    torch.testing.assert_close(actual[1], (upstream * expected_dz).sum())
    torch.testing.assert_close(actual[2], (upstream * expected_bit).sum())


@pytest.mark.parametrize("bits", [4, 8])
def test_activation_quantizer_has_2_pow_b_levels_and_exact_zero(bits):
    x = torch.cat([torch.randn(10000), torch.zeros(10)])
    out = ActivationQuantizer(bits)(x)
    assert out.unique().numel() <= 2**bits
    assert torch.all(out[-10:] == 0)
    assert (out - x).abs().max() <= (x.max() - x.min()) / (2**bits - 1)


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_lsq_initialization_and_integer_grid(bits, signed):
    x = torch.tensor([-1., 0., 0.5, 2.]) if signed else torch.tensor([0., 0.5, 2.])
    q = LSQActivationQuantizer(bits)
    q(x)
    qmin, qmax = (-2 ** (bits - 1), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    assert q.qmin == qmin and q.qmax == qmax
    torch.testing.assert_close(q.scale, 2 * x.abs().mean() / math.sqrt(qmax))
    with torch.no_grad():
        q.scale.fill_(1)
    x = torch.linspace(qmin - 2, qmax + 2, 10001)
    out = q(x)
    assert out.unique().numel() == 2**bits
    assert torch.equal(out, x.round().clamp(qmin, qmax))
    assert q(torch.zeros(1)).item() == 0


@pytest.mark.parametrize("signed,qmin,qmax", [(False, 0, 3), (True, -2, 1)])
def test_lsq_clipping_and_scale_gradients(signed, qmin, qmax):
    q = LSQActivationQuantizer(2, signed=signed)
    q.initialize(torch.ones(1, 5))
    with torch.no_grad():
        q.scale.fill_(1)
    x = torch.tensor([[qmin - .25, qmin + .25, .75, qmax - .25, qmax + .25]], requires_grad=True)
    upstream = torch.tensor([[1., 2., 3., 4., 5.]])
    (q(x) * upstream).sum().backward()
    inside = (x.detach() > qmin) & (x.detach() < qmax)
    expected_scale = torch.where(inside, x.detach().round() - x.detach(), x.detach().clamp(qmin, qmax))
    expected_scale = (expected_scale * upstream).sum() / math.sqrt(5 * qmax)
    torch.testing.assert_close(x.grad, upstream * inside)
    torch.testing.assert_close(q.scale.grad, expected_scale)


def test_lsq_scale_gradient_does_not_depend_on_batch_partition():
    gradients = []
    for batch_size in (1, 4):
        q = LSQActivationQuantizer(4, signed=False)
        q.initialize(torch.ones(1, 3))
        with torch.no_grad():
            q.scale.fill_(1)
        q(torch.tensor([[.25, 1.25, 20.]]).repeat(batch_size, 1)).mean().backward()
        gradients.append(q.scale.grad)
    torch.testing.assert_close(*gradients)


def test_lsq_eval_is_independent_of_batch_composition():
    q = LSQActivationQuantizer(4)
    x = torch.linspace(0, 1, 101).reshape(1, -1)
    q.initialize(x)
    q.eval()
    scale = q.scale.detach().clone()
    assert torch.equal(q(x), q(torch.cat([x, torch.full_like(x, 100)]))[:1])
    assert torch.equal(q.scale, scale)


@pytest.mark.parametrize("signed", [False, True])
def test_lsq_checkpoint_restores_scale_and_code_range(signed):
    q = LSQActivationQuantizer(4)
    q(torch.tensor([-1., 0., 1.]) if signed else torch.tensor([0., 1.]))
    restored = LSQActivationQuantizer(4)
    restored.load_state_dict(q.state_dict())
    x = torch.tensor([0., 100.])
    assert torch.equal(restored(x), q(x))
    assert torch.equal(restored.scale, q.scale)
    assert restored.qmin == q.qmin and restored.qmax == q.qmax


def test_lsq_zero_initialization_and_negative_scale_stay_finite():
    q = LSQActivationQuantizer(4)
    x = torch.zeros(2, 3, requires_grad=True)
    q(x).sum().backward()
    assert q.scale > 0 and torch.isfinite(q.scale.grad)
    assert q.qmin < 0
    with torch.no_grad():
        q.scale.fill_(-1)
    assert torch.equal(q(torch.tensor([-1., 0., 1.])), torch.tensor([-1., 0., 1.]))


def test_lsq_initialized_quantizer_can_be_traced():
    q = LSQActivationQuantizer(4)
    x = torch.randn(2, 5)
    q.initialize(x)
    traced = torch.jit.trace(q, x)
    assert torch.equal(traced(x), q(x))


@pytest.mark.parametrize("bits", [1, 17, 32])
def test_lsq_rejects_unsupported_bitwidth(bits):
    with pytest.raises(ValueError, match="LSQ activation bits"):
        LSQActivationQuantizer(bits)


def test_upper_tail_selection_matches_tied_and_strided_values():
    for values in (torch.randn(20001), torch.randint(-3, 4, (20001,)).float()):
        for source in (values, values[::2]):
            ordered = source.sort().values
            for percentile in (0.95, 0.99, 0.995, 0.999, 1.0):
                position = percentile * (source.numel() - 1)
                low = int(position)
                count = 1 if position == low else 2
                assert torch.equal(upper_tail_values(source, low, count), ordered[low:low + count])
