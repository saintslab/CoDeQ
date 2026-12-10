"""Exercise make's dependency tracking without needing a CUDA compiler."""
from pathlib import Path
import shlex
import shutil
import subprocess


def test_build_settings_invalidate_libraries_but_identical_build_is_a_noop(tmp_path):
    root = Path(__file__).resolve().parents[1]/"benchmarks/matmul"
    shutil.copy2(root/"Makefile", tmp_path/"Makefile")
    (tmp_path/"native").mkdir()
    for name in ("bridge", "dense", "sparse", "marlin", "flash", "spinfer"):
        (tmp_path/"native"/(name+".cu")).write_text("// dependency\n")
    log = tmp_path/"calls.txt"
    compiler = tmp_path/"nvcc"
    compiler.write_text("#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'fake nvcc v1'; exit; fi\nprintf '%s\\n' \"$*\" >> "+shlex.quote(str(log))+"\nwhile [ \"$1\" != -o ]; do shift; done\ntouch \"$2\"\n")
    compiler.chmod(0o700)

    def build(arch):
        subprocess.run(["make", "-s", f"NVCC={compiler}", f"CUDA_ARCH={arch}"], cwd=tmp_path, check=True)
        return len(log.read_text().splitlines())

    assert build(80) == 6
    assert build(80) == 6
    assert build(86) == 12
    assert build(80) == 18
    compiler.write_text(compiler.read_text().replace("fake nvcc v1", "fake nvcc v2"))
    assert build(80) == 24
