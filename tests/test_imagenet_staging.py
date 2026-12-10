"""Byte-preserving staging, recovery, reuse, and isolated runtime paths."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from codeq.imagenet import staging


@pytest.fixture
def images(tmp_path):
    source = tmp_path / "source"
    for split in ("train", "val"):
        for name in ("n0002", "n0001"):
            directory = source / split / name
            directory.mkdir(parents=True)
            for index in range(2):
                (directory / f"{index}.JPEG").write_bytes(f"{split}/{name}/{index}".encode())
    return source


def contents(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*.JPEG")}


def test_staging_preserves_bytes_labels_source_and_reuses_completed_classes(images, tmp_path, monkeypatch):
    expected = contents(images)
    destination = tmp_path / "scratch"
    assert staging.stage(images, destination, workers=2) == destination
    assert contents(destination) == contents(images) == expected
    record = json.loads((destination / ".ready").read_text())
    assert record["classes"] == ["n0001", "n0002"]
    assert record["train_images"] == record["validation_images"] == 4
    monkeypatch.setattr(staging.shutil, "copy2", lambda *args: pytest.fail("Completed class was recopied"))
    monkeypatch.setattr(staging, "_images", lambda *args, **kwargs: pytest.fail("Completed staging rescanned all images"))
    staging.stage(images, destination, workers=2)


def test_interrupted_staging_recovers_without_publishing_ready(images, tmp_path, monkeypatch):
    destination = tmp_path / "scratch"
    original = staging.shutil.copy2
    calls = 0

    def interrupted(source, target):
        nonlocal calls
        calls += 1
        if calls == 3:
            Path(target).write_bytes(b"partial")
            raise OSError("test interruption")
        return original(source, target)

    monkeypatch.setattr(staging.shutil, "copy2", interrupted)
    with pytest.raises(OSError, match="test interruption"):
        staging.stage(images, destination, workers=1)
    assert not (destination / ".ready").exists()
    monkeypatch.setattr(staging.shutil, "copy2", original)
    staging.stage(images, destination, workers=1)
    assert contents(destination) == contents(images)
    assert not list(destination.rglob("*.stage-tmp"))


def test_staging_refreshes_a_same_size_source_edit(images, tmp_path):
    destination = staging.stage(images, tmp_path / "scratch")
    sample = images / "train/n0001/0.JPEG"
    stat = sample.stat()
    sample.write_bytes(b"x" * stat.st_size)
    os.utime(sample, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    staging.stage(images, destination, verify=True)
    assert contents(destination) == contents(images)


def test_staging_rejects_overlap_wrong_source_and_unmanaged_data(images, tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        staging.stage(images, images / "scratch")
    assert not (images / "scratch").exists()
    destination = staging.stage(images, tmp_path / "scratch")
    other = tmp_path / "different-source"
    staging.shutil.copytree(images, other)
    with pytest.raises(ValueError, match="different source"):
        staging.stage(other, destination)
    unmanaged = tmp_path / "unmanaged"
    unmanaged.mkdir()
    (unmanaged / "keep.txt").write_text("keep me")
    with pytest.raises(ValueError, match="unmanaged"):
        staging.stage(images, unmanaged)
    assert (unmanaged / "keep.txt").read_text() == "keep me"


@pytest.mark.parametrize("split", ["train", "val"])
@pytest.mark.parametrize("mode", ["reuse", "audit", "recover"])
def test_staging_rejects_symlinked_split_without_touching_external_files(images, tmp_path, split, mode):
    original = contents(images)
    destination = staging.stage(images, tmp_path / "scratch", workers=1)
    (destination / split).rename(tmp_path / "saved-split")
    outside = tmp_path / "outside"
    staging.shutil.copytree(images / split, outside)
    (outside / "n0001/0.JPEG").write_bytes(b"keep-this-external-file")
    before = contents(outside)
    (destination / split).symlink_to(outside, target_is_directory=True)
    if mode == "recover":
        (destination / ".ready").unlink()
    with pytest.raises(ValueError, match="symlink|escapes"):
        staging.stage(images, destination, workers=1, verify=mode == "audit")
    assert contents(outside) == before
    assert contents(images) == original


@pytest.mark.parametrize("name", [".stage.lock", ".complete", ".ready.tmp"])
def test_staging_rejects_symlinked_control_paths(images, tmp_path, name):
    destination = staging.stage(images, tmp_path / "scratch", workers=1)
    target = destination / name
    if target.exists():
        target.rename(tmp_path / "saved-control")
    outside = tmp_path / "outside"
    if name == ".complete":
        outside.mkdir()
        victim = outside / "keep.txt"
    else:
        victim = outside
    victim.write_bytes(b"keep-this-external-file")
    target.symlink_to(outside, target_is_directory=name == ".complete")
    with pytest.raises(ValueError, match="symlink|escapes"):
        staging.stage(images, destination, workers=1, verify=True)
    assert victim.read_bytes() == b"keep-this-external-file"
    if outside.is_dir():
        assert list(outside.iterdir()) == [victim]


def test_staging_accepts_source_split_symlinks_but_copies_real_files(images, tmp_path):
    shared = tmp_path / "shared-train"
    (images / "train").rename(shared)
    (images / "train").symlink_to(shared, target_is_directory=True)
    destination = staging.stage(images, tmp_path / "scratch", workers=1)
    assert (images / "train").is_symlink()
    assert contents(destination / "train") == contents(shared)
    assert all(not path.is_symlink() for path in (destination / "train").rglob("*"))


def test_staging_preserves_imagefolder_samples_beneath_nested_symlinks(images, tmp_path):
    from torchvision.datasets import ImageFolder

    shared = tmp_path / "shared/nested"
    shared.mkdir(parents=True)
    (shared / "extra.JPEG").write_bytes(b"nested image")
    link = images / "train/n0001/shared"
    link.symlink_to(shared.parent, target_is_directory=True)
    source = ImageFolder(images / "train")
    destination = staging.stage(images, tmp_path / "scratch", workers=1)
    staged = ImageFolder(destination / "train")
    assert source.class_to_idx == staged.class_to_idx
    assert [(Path(path).relative_to(source.root), label) for path, label in source.samples] == [
        (Path(path).relative_to(staged.root), label) for path, label in staged.samples]
    for (original, _), (copy, _) in zip(source.samples, staged.samples):
        assert Path(original).read_bytes() == Path(copy).read_bytes()
    assert link.is_symlink()
    assert not any(path.is_symlink() for path in destination.rglob("*"))


def test_staging_rejects_cyclic_source_directories(images, tmp_path):
    directory = images / "train/n0001"
    (directory / "cycle").symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="Directory cycle"):
        staging.stage(images, tmp_path / "scratch", workers=1)
    assert not (tmp_path / "scratch/.ready").exists()


def test_standalone_staging_needs_only_standard_library(images, tmp_path):
    destination = tmp_path / "scratch"
    subprocess.run([sys.executable, "-S", "-m", "codeq.imagenet.staging", "--source", str(images),
                    "--destination", str(destination)], check=True, capture_output=True, text=True)
    assert contents(destination) == contents(images)


def test_explicit_audit_detects_a_corrupted_sample(images, tmp_path):
    destination = staging.stage(images, tmp_path / "scratch")
    sample = destination / "train/n0001/0.JPEG"
    sample.write_bytes(b"x" * sample.stat().st_size)
    with pytest.raises(RuntimeError, match="checksum differs"):
        staging.stage(images, destination, verify=True)
    assert not (destination / ".ready").exists()


def test_training_loader_uses_staging_without_changing_source_config(tmp_path, monkeypatch):
    from dataclasses import replace
    from PIL import Image
    from codeq import data
    from codeq.config import IMAGENET_CONFIGS
    from codeq.imagenet.data import loaders

    source, destination = tmp_path / "source", tmp_path / "scratch"
    for split in ("train", "val"):
        for name in ("n0001", "n0002"):
            directory = source / split / name
            directory.mkdir(parents=True)
            Image.new("RGB", (260, 270), (100, 120, 140)).save(directory / "image.JPEG")
    monkeypatch.setitem(data.NUM_CLASSES, "imagenet", 2)
    cfg = replace(IMAGENET_CONFIGS["deit_tiny"], device="cpu", precision="fp32", imagenet_backend="pytorch",
                  imagenet_cache_validation=False, workers=0, batch_size=2,
                  data_dir=str(source), imagenet_scratch_dir=str(destination))
    training, validation = loaders(cfg)
    assert training.dataset.root == destination / "train"
    assert validation.dataset.root == destination / "val"
    assert cfg.data_dir == str(source)
    assert next(iter(validation))[0].shape == (2, 3, 224, 224)
