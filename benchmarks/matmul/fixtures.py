"""Lossless current-quantizer exports and reproducible synthetic matrices."""
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch

from codeq.quantization import make_weight_quantizer, quantile
from codeq.config import Config


def pack(codes):
    codes = codes.detach().cpu().reshape(-1)
    if codes.dtype != torch.uint8 or bool((codes > 14).any()):
        raise ValueError("Expected uint8 codes 0..14; code 15 is reserved")
    if codes.numel() % 2:
        codes = torch.cat((codes, codes.new_zeros(1)))
    return codes[::2] | (codes[1::2] << 4)


def unpack(packed, count):
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count + 1) // 2 or count < 1:
        raise ValueError("Invalid packed matrix length/type")
    if count % 2 and int(packed[-1]) >> 4:
        raise ValueError("Nonzero padding nibble")
    codes = torch.stack((packed & 15, packed >> 4), dim=1).flatten()[:count]
    if bool((codes > 14).any()):
        raise ValueError("Reserved code 15")
    return codes.long()


@torch.no_grad()
def export_matrix(quantizer, master):
    if master.ndim != 2 or master.numel() == 0 or master.dtype != torch.float32 or not bool(torch.isfinite(master).all()):
        raise ValueError("Export a finite FP32 matrix before casting model weights")
    bits = float(quantizer.bits())
    if bits not in (2, 3, 4):
        raise ValueError("Packed backends support frozen 2/3/4-bit weights in a four-bit container")
    effective = quantizer(master).detach().cpu().contiguous()
    if not bool(torch.isfinite(effective).all()):
        raise ValueError("Nonfinite quantizer output")
    values, inverse = torch.unique(effective.flatten(), return_inverse=True)
    nonzero = values[values != 0]
    if nonzero.numel() > 14:
        raise ValueError("More than 14 nonzero reconstruction values")
    table = torch.zeros(16, dtype=torch.float32)
    table[1:1+len(nonzero)] = nonzero
    mapping = (values != 0).cumsum(0)
    mapping[values == 0] = 0
    codes = mapping[inverse].to(torch.uint8)
    if not torch.equal(effective.flatten(), table[codes.long()]):
        raise ValueError("Export changed the FP32 quantized weights")
    half = effective.half()
    if not bool(torch.isfinite(half).all()) or not torch.equal(half == 0, effective == 0):
        raise ValueError("FP16 conversion overflowed or changed zero support")
    return {"format": "codeq-lut4-v1", "shape": list(master.shape), "bits": int(bits),
            "table": table, "packed": pack(codes),
            "sparsity": float((half == 0).float().mean()),
            "distinct_fp16_values": int(half.unique().numel()),
            "quantizer_state": {k: v.detach().cpu() for k, v in quantizer.state_dict().items()}}


def reconstruct(payload):
    if payload.get("format") != "codeq-lut4-v1":
        raise ValueError("Unknown matrix format")
    n, k = payload["shape"]
    if not (type(n) is type(k) is int and 0 < n <= 65536 and 0 < k <= 65536 and n*k < 2147483616):
        raise ValueError("Invalid matrix shape")
    table = payload["table"]
    if table.shape != (16,) or table.dtype != torch.float32 or not bool(torch.isfinite(table).all()) or float(table[0]) != 0:
        raise ValueError("Invalid codebook")
    codes = unpack(payload["packed"], n*k)
    return table[codes].reshape(n, k).half()


def synthetic(n, k, sparsity, seed, variant="deadzone_clamped"):
    if not (0 <= sparsity <= .99):
        raise ValueError("P99 fixtures support target sparsities from 0 through .99")
    master = torch.randn(n, k, generator=torch.Generator().manual_seed(seed)) * (2/k)**.5
    cfg = Config(w_bits=4, quantizer_variant=variant)
    quantizer = make_weight_quantizer(cfg, master)
    radius = quantizer.statistic(master)
    threshold = quantile(master.abs(), sparsity) if sparsity else radius*0
    retained = (1 - threshold/radius.clamp_min(torch.finfo(master.dtype).tiny)).clamp(0, 1)
    with torch.no_grad():
        quantizer.theta_dz.copy_(retained)
    payload = export_matrix(quantizer, master)
    payload["source"] = {"kind": "synthetic", "seed": seed, "target_sparsity": sparsity,
                         "config": asdict(cfg)}
    return payload


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    reconstruct(payload)
    torch.save(payload, path)
    return file_hash(path)
