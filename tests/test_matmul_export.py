import pytest
import torch

from benchmarks.matmul.fixtures import export_matrix, pack, reconstruct, synthetic, unpack
from codeq.quantization import make_weight_quantizer
from codeq.config import Config


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("variant", ["deadzone_clamped", "magnitude_uniform_sigmoid"])
def test_current_quantizer_exports_exact_weights(variant, bits):
    weight = torch.randn(16, 32, generator=torch.Generator().manual_seed(4))*.1
    q = make_weight_quantizer(Config(w_bits=bits, quantizer_variant=variant, init_theta_dz=.8), weight)
    assert torch.equal(reconstruct(export_matrix(q, weight)), q(weight).detach().half())


def test_all_zero_and_odd_matrices_roundtrip():
    weight = torch.zeros(3, 5)
    q = make_weight_quantizer(Config(), weight)
    payload = export_matrix(q, weight)
    assert payload["sparsity"] == 1
    assert torch.equal(reconstruct(payload), weight.half())
    codes = torch.arange(15, dtype=torch.uint8)
    assert torch.equal(unpack(pack(codes), 15), codes.long())
    with pytest.raises(ValueError, match="reserved"):
        pack(torch.tensor([15], dtype=torch.uint8))
    bad = pack(codes); bad[-1] |= 16
    with pytest.raises(ValueError, match="padding"):
        unpack(bad, 15)


def test_wider_precision_is_rejected_instead_of_requantized():
    weight = torch.randn(8, 16)
    q = make_weight_quantizer(Config(w_bits=8), weight)
    with pytest.raises(ValueError, match="2/3/4"):
        export_matrix(q, weight)


def test_synthetic_fixture_is_reproducible_and_reports_level_collapse():
    a, b = synthetic(32, 64, .8, 17), synthetic(32, 64, .8, 17)
    assert torch.equal(a["packed"], b["packed"]) and torch.equal(a["table"], b["table"])
    assert a["sparsity"] == pytest.approx(.8, abs=.01)
    assert synthetic(32, 64, .99, 17)["distinct_fp16_values"] <= 3
