"""ImageNet runtime thread setup."""
from contextlib import contextmanager


@contextmanager
def runtime_context(cfg):
    # Match the measured launch setup without changing regular/CIFAR workers.
    if not cfg.device.startswith("cuda"):
        yield
        return
    import torch

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous_threads)
