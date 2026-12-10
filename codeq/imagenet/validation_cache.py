"""Cache deterministic validation crops as uint8 host tensors.

Independent of the training backend. Normalization is reconstructed exactly
on the evaluation device from the original preprocessing lookup table.
"""


class CachedValidation:
    def __init__(self, loader, lookup, device):
        import torch

        self.loader = loader
        self.device = device
        self.lookup = lookup.to(device)
        self.channels = torch.arange(3, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for pixels, labels in self.loader:
            pixels = pixels.to(self.device, non_blocking=True)
            yield self.lookup[self.channels, pixels.long()], labels


def cache_validation(loader, device):
    from copy import copy

    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision import transforms

    dataset = copy(loader.dataset)
    ops = getattr(dataset.transform, "transforms", ())
    if (len(ops) < 2 or not isinstance(ops[-2], transforms.ToTensor)
            or not isinstance(ops[-1], transforms.Normalize)):
        raise ValueError("ImageNet validation caching requires PIL crops followed by ToTensor and Normalize")
    # A table built by the existing CPU transforms preserves every FP32 value.
    ramp = Image.frombytes("RGB", (256, 1), bytes(value for value in range(256) for _ in range(3)))
    lookup = transforms.Compose(ops[-2:])(ramp)[:, 0].contiguous()
    dataset.transform = transforms.Compose([*ops[:-2], transforms.PILToTensor()])
    # Keep the extra cache-building iterator independent of the training RNG.
    builder = DataLoader(dataset, batch_size=loader.batch_size, num_workers=loader.num_workers,
        prefetch_factor=loader.prefetch_factor, generator=torch.Generator())
    print(f"Caching {len(dataset):,} ImageNet validation crops in host RAM", flush=True)
    pixels = targets = None
    offset = 0
    for images, labels in builder:
        if pixels is None:
            if images.dtype != torch.uint8 or images.shape[1] != 3:
                raise ValueError("ImageNet validation caching requires RGB uint8 crops")
            pixels = images.new_empty((len(dataset), *images.shape[1:]))
            targets = labels.new_empty((len(dataset),))
        end = offset + len(images)
        pixels[offset:end].copy_(images)
        targets[offset:end].copy_(labels)
        offset = end
    if pixels is None:
        raise ValueError("ImageNet validation caching requires a nonempty validation set")
    cached = DataLoader(TensorDataset(pixels, targets), batch_size=loader.batch_size,
        pin_memory=loader.pin_memory)
    return CachedValidation(cached, lookup, device)
