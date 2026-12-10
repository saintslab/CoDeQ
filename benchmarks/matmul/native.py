"""Small ctypes interface; importing it does not load CUDA libraries."""
import ctypes
from pathlib import Path

import torch

FACTORIES = {"fp16": ("dense", "make_dense"), "cusparse": ("sparse", "make_sparse"),
             "marlin": ("marlin", "make_dense4_fused"), "flash": ("flash", "make_flash_fused"),
             "spinfer": ("spinfer", "make_spinfer_fused")}


class Native:
    def __init__(self, kind, weight, table, x, y, directory=None):
        self.pointer = None
        if kind not in FACTORIES:
            raise ValueError(kind)
        if weight.ndim != 2 or weight.dtype != torch.float16 or table.shape != (16,):
            raise ValueError("Expected an FP16 weight matrix and 16 lookup values")
        self.n, self.k = weight.shape
        self.rows, self.device = x.shape[0], x.device
        self._check(x, y)
        if self.device.index != torch.cuda.current_device():
            raise ValueError("Select the input CUDA device before creating a native backend")
        directory = Path(directory or Path(__file__).parent/"build").resolve()
        self.api = ctypes.CDLL(str(directory/"libbridge.so"))
        api = self.api
        api.cq_error.restype = ctypes.c_char_p
        api.cq_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
        api.cq_create.restype = ctypes.c_void_p
        api.cq_configure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        api.cq_options.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        api.cq_run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
        for name in ("cq_stored", "cq_workspace"):
            getattr(api, name).argtypes = [ctypes.c_void_p]
            getattr(api, name).restype = ctypes.c_size_t
        api.cq_destroy.argtypes = [ctypes.c_void_p]
        api.cq_versions.argtypes = [ctypes.c_void_p]
        host, lut = weight.detach().cpu().contiguous(), table.detach().half().cpu().contiguous()
        library, factory = FACTORIES[kind]
        self.pointer = api.cq_create(str(directory/f"lib{library}.so").encode(), factory.encode(),
            host.data_ptr(), lut.data_ptr(), self.n, self.k, self.rows,
            x.data_ptr(), y.data_ptr(), torch.cuda.current_stream(self.device).cuda_stream)
        if not self.pointer:
            raise RuntimeError(api.cq_error().decode())

    def _check(self, x, y):
        if (x.shape != (self.rows, self.k) or y.shape != (self.rows, self.n)
                or x.device != self.device or y.device != self.device or x.device.type != "cuda"
                or x.dtype != torch.float16 or y.dtype != torch.float16
                or not x.is_contiguous() or not y.is_contiguous()):
            raise ValueError("Expected contiguous CUDA FP16 matrices with matching shapes/device")

    def _status(self, code):
        if code < 0:
            raise RuntimeError(self.api.cq_error().decode())
        return code

    def configure(self, config):
        self._status(self.api.cq_configure(self.pointer, *config))

    def options(self):
        count = self._status(self.api.cq_options(self.pointer, None, 0))
        data = (ctypes.c_int * (3*count))()
        self._status(self.api.cq_options(self.pointer, data, count))
        return [tuple(data[3*i:3*i+3]) for i in range(count)]

    def run(self, x, y):
        self._check(x, y)
        self._status(self.api.cq_run(self.pointer, x.data_ptr(), y.data_ptr(),
            torch.cuda.current_stream(self.device).cuda_stream))

    def memory(self):
        return {"stored_weight_bytes": self.api.cq_stored(self.pointer),
                "workspace_bytes": self.api.cq_workspace(self.pointer)}

    def versions(self):
        values = (ctypes.c_int * 4)()
        self._status(self.api.cq_versions(values))
        return dict(zip(("cuda_runtime", "cuda_driver", "cublasLt", "cusparse"), values))

    def close(self):
        if self.pointer:
            self.api.cq_destroy(self.pointer)
            self.pointer = None

    def __del__(self):
        self.close()


def candidates(kind, n, k, rows, sms, quick=False):
    splits = [s for s in (1, 2, 4, 8, 16, 32, 64) if k % (64*s) == 0]
    if quick:
        splits = [1]
    if kind == "cusparse":
        return [(alg, row, pp) for alg in ((3,) if quick else (1, 2, 3))
                for row in (0, 1) for pp in ((0,) if quick else (0, 1))]
    if kind == "marlin":
        grids = {sms} if quick else {max(1, sms//4), max(1, sms//2), sms, sms*2, n//128}
        return [(tile, grid, lookup) for tile in range(2 if rows == 8 else 4)
                for grid in sorted(grids) if 1 <= grid <= 432 for lookup in ((0,) if quick else (0, 1))]
    if kind == "flash":
        return [(tile, split, policy) for tile in ((0,) if quick else (0, 1))
                for split in splits for policy in ((1,) if quick else (1, 2, 4, 5))]
    if kind == "spinfer":
        return [(0, split, mode) for split in splits for mode in ((1,) if quick else (0, 1, 2, 3))]
    raise ValueError(kind)
