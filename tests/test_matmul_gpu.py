"""Run on a CUDA allocation after building benchmarks/matmul."""
import pytest
import torch

from benchmarks.matmul.native import FACTORIES, Native, candidates
from benchmarks.matmul.run import ROOT, measure, quality

libraries = ["bridge"] + [library for library, _ in FACTORIES.values()]
built = all((ROOT/"build"/f"lib{name}.so").is_file() for name in libraries)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not built,
    reason="Requires CUDA and the optional native benchmark build")


@pytest.mark.parametrize("kind", FACTORIES)
@pytest.mark.parametrize("rows", [8, 128])
@pytest.mark.parametrize("pattern", ["empty", "first_last", "dense", "alternating_tiles"])
@torch.inference_mode()
def test_kernel_eager_and_graph_sparse_edges(kind, rows, pattern):
    signed = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, 0])
    table = signed*.0037+signed.sign()*.0191
    codes = torch.zeros(256, 256, dtype=torch.long)
    if pattern == "first_last":
        codes[0, 0], codes[-1, -1] = 14, 7
    elif pattern in ("dense", "alternating_tiles"):
        codes = (torch.arange(256*256).reshape(256, 256) % 14)+1
        if pattern == "alternating_tiles":
            ids = torch.arange(256)//64
            codes[(ids[:, None]+ids[None, :]) % 2 == 0] = 0
    weight = table[codes].half()
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(rows, 256, generator=generator, dtype=torch.float16).cuda()
    y = torch.empty(rows, 256, dtype=torch.float16, device="cuda")
    reference = torch.nn.functional.linear(x, weight.cuda())
    backend = Native(kind, weight, table, x, y)
    try:
        options = backend.options()[:1] if kind == "fp16" else candidates(kind, 256, 256, rows,
            torch.cuda.get_device_properties(0).multi_processor_count, quick=True)
        for config in options:
            backend.configure(config)
            y.fill_(float("nan")); backend.run(x, y)
            assert quality(y, reference)["passed"]
            measure(lambda: backend.run(x, y), y, None, samples=2, warmup=1, settle_ms=0)
            assert quality(y, reference)["passed"]
    finally:
        backend.close()
