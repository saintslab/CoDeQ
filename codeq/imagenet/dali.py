"""Optional GPU training loader; no training loop or validation policy."""
import math
import random

from .augmentations import _rand_augment, _rand_augment_suite


class DaliTrainLoader:
    """Rebuild each epoch from (run seed, epoch), including after checkpoint resume.

    DALI has its own prefetch and RNG state. Rebuilding avoids an opaque iterator
    checkpoint and makes calibration/reiteration independent of the next epoch.
    No padding images enter training; the final partial batch is retained.
    """
    def __init__(self, cfg, samples):
        self.cfg, self.samples, self.epoch = cfg, samples, 1
        from codeq.data import imagenet_settings
        from .data import imagenet_augmentations

        self.randaugment, self.random_erasing = imagenet_augmentations(cfg)
        self.settings = imagenet_settings(cfg)

    def __len__(self):
        return math.ceil(len(self.samples) / self.cfg.batch_size)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def epoch_samples(self):
        samples = list(self.samples)
        random.Random(self.epoch_seed()).shuffle(samples)
        return samples

    def epoch_seed(self):
        return (self.cfg.seed + 1000003 * self.epoch) % (2**31 - 1)

    def __iter__(self):
        import torch
        from nvidia.dali import fn, pipeline_def, types
        from nvidia.dali.plugin.pytorch import DALIGenericIterator, LastBatchPolicy

        files, labels = zip(*self.epoch_samples())
        # Construct Python/NumPy callbacks outside conditional graph conversion.
        operations = _rand_augment_suite(self.settings["mean"]) if self.randaugment else None

        @pipeline_def(enable_conditionals=self.randaugment)
        def pipeline():
            encoded, target = fn.readers.file(files=list(files), labels=list(labels),
                random_shuffle=False, pad_last_batch=True, name="Reader")
            image = fn.decoders.image_random_crop(encoded, device="mixed", output_type=types.RGB,
                random_aspect_ratio=[0.75, 4 / 3], random_area=[0.08, 1.0], num_attempts=10, affine=False)
            image = fn.resize(image, device="gpu", resize_x=self.settings["input_size"][2],
                resize_y=self.settings["input_size"][1],
                interp_type=types.INTERP_CUBIC, antialias=True)
            mirror = fn.random.coin_flip(probability=0.5)
            if self.randaugment:
                image = fn.flip(image, device="gpu", horizontal=mirror)
                image = _rand_augment(image, operations, self.settings["input_size"][1:])
                mirror = False
            image = fn.crop_mirror_normalize(image, device="gpu", dtype=types.FLOAT, output_layout="CHW",
                mean=[255 * x for x in self.settings["mean"]],
                std=[255 * x for x in self.settings["std"]], mirror=mirror)
            return image, target.gpu()

        device = torch.device(self.cfg.device)
        device_id = torch.cuda.current_device() if device.index is None else device.index
        pipe = pipeline(batch_size=self.cfg.batch_size, num_threads=max(1, self.cfg.workers),
                        device_id=device_id, seed=self.epoch_seed(), prefetch_queue_depth=self.cfg.prefetch_factor)
        iterator = DALIGenericIterator(pipe, ["images", "labels"], reader_name="Reader",
            auto_reset=False, prepare_first_batch=False,
            last_batch_policy=LastBatchPolicy.PARTIAL)
        erase = None
        if self.random_erasing:
            from timm.data.random_erasing import RandomErasing
            erase = RandomErasing(probability=0.25, mode="pixel", device=device)
        for batch in iterator:
            image = batch[0]["images"]
            yield erase(image) if erase else image, batch[0]["labels"].reshape(-1).long()
