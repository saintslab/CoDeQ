"""DALI implementation of the checkpoint RandAugment policy."""

def _rand_augment_suite(mean):
    """timm rand-m9-mstd0.5-inc1 operation ranges, using DALI GPU operators.

    GPU warp uses bilinear interpolation (DALI's supported warp filter), while
    the initial resize stays bicubic. Fill colors match the checkpoint mean.
    DALI/PIL equalization, filtering and integer rounding are not bit-identical.
    """
    import numpy as np
    from nvidia.dali import fn, types
    from nvidia.dali.auto_aug import augmentations as a
    from nvidia.dali.auto_aug.core import augmentation, _Augmentation
    from nvidia.dali.pipeline import do_not_convert

    class MagnitudeTable(_Augmentation):
        # Pure NumPy lookup-table construction must not become graph control flow.
        @do_not_convert
        def _map_mags_to_params(self, magnitudes):
            return super()._map_mags_to_params(magnitudes)

    def geometry(aug, limits, convert=None, use_shape=False):
        def apply(data, parameter, shape):
            # Centering before a zero-filled warp preserves RGB-specific fill.
            fill = types.Constant(np.array([round(255*x) for x in mean], dtype=np.float32), device="gpu")
            options = {"shape": shape} if use_shape else {}
            result = aug.op(fn.cast(data, dtype=types.FLOAT) - fill, parameter,
                            fill_value=0, interp_type=types.INTERP_LINEAR, **options)
            return fn.cast(result + fill, dtype=types.UINT8)
        return augmentation(mag_range=limits, randomly_negate=True, mag_to_param=convert,
                            name=aug.name)(apply)

    def poster_mask(magnitude):
        bits = 4 - int(magnitude * 0.4)
        return np.uint8(0 if bits == 0 else (255 << (8-bits)) & 255)

    def solar_threshold(magnitude):
        return np.float32(256 - int(magnitude * 25.6))

    operations = [a.auto_contrast, a.equalize, a.invert,
        geometry(a.rotate, (0, 30)),
        a.posterize.augmentation((0, 10), False, poster_mask),
        a.solarize.augmentation((0, 10), False, solar_threshold), a.solarize_add,
        a.color.augmentation((0, 0.9), True, a.shift_enhance_range),
        a.contrast.augmentation((0, 0.9), True, a.shift_enhance_range),
        a.brightness.augmentation((0, 0.9), True, a.shift_enhance_range),
        a.sharpness.augmentation((0, 0.9), True, a.sharpness_kernel),
        geometry(a.shear_x, (0, 0.3), a.warp_x_param),
        geometry(a.shear_y, (0, 0.3), a.warp_y_param),
        geometry(a.translate_x, (0, 0.45), a.warp_x_param, use_shape=True),
        geometry(a.translate_y, (0, 0.45), a.warp_y_param, use_shape=True)]
    return [op.augmentation(augmentation_cls=MagnitudeTable) for op in operations]


def _rand_augment(image, operations, shape):
    from nvidia.dali import fn, math as dali_math, types
    from nvidia.dali.auto_aug import augmentations as a
    from nvidia.dali.auto_aug.core import select, signed_bin

    operations = [*operations, a.identity]
    for _ in range(2):
        chosen = fn.random.uniform(values=list(range(15)), dtype=types.INT32)
        apply = fn.cast(fn.random.coin_flip(probability=0.5), dtype=types.INT32)
        chosen = apply * chosen + (1-apply) * 15
        # 0.001 magnitude resolution retains timm's Gaussian strength sampling.
        magnitude = fn.cast(dali_math.clamp(fn.random.normal(mean=9., stddev=0.5)*1000, 0, 10000), dtype=types.INT32)
        image = select(operations, chosen, image, magnitude_bin=signed_bin(magnitude),
                       num_magnitude_bins=10001, shape=shape)
    return image
