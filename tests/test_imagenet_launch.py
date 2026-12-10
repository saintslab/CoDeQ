"""The ImageNet extension stays opt-in through planning."""
from dataclasses import replace
import subprocess
import sys

import pytest

from codeq.config import BASE_CONFIGS, validate


def test_regular_cifar_validation_does_not_import_imagenet():
    program = "from codeq.config import BASE_CONFIGS; from codeq.utils.experiments import validate; import sys; "
    program += "validate(BASE_CONFIGS['resnet20']); assert not any(n.startswith('codeq.imagenet') for n in sys.modules)"
    subprocess.run([sys.executable, "-S", "-c", program], check=True)


@pytest.mark.parametrize("settings", [
    {"imagenet_scratch_dir": "/scratch/imagenet"},
    {"imagenet_cache_validation": True},
    {"imagenet_backend": "dali"},
])
def test_cifar_rejects_imagenet_input_options(settings):
    with pytest.raises(ValueError, match="ImageNet"):
        validate(replace(BASE_CONFIGS["resnet20"], **settings))
