"""Stage an existing train/val ImageFolder without changing image bytes.

Standalone, standard-library-only utility. An exclusive lock lets concurrent
jobs reuse one node-local copy. Interrupted copies resume by class; completion
is recorded only after filename/size and per-class sample checksum checks.
The source is read-only. Nothing outside the explicit destination is written.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}


def _classes(root):
    classes = {}
    for split in ("train", "val"):
        directory = root / split
        if not directory.is_dir():
            raise ValueError(f"Missing ImageFolder split: {directory}")
        classes[split] = sorted(p.name for p in directory.iterdir() if p.is_dir())
    if not classes["train"] or classes["train"] != classes["val"]:
        raise ValueError("Staging requires nonempty, matching train/val class directories")
    return classes["train"]


def _images(directory, *, metadata=False):
    files = {}
    # ImageFolder follows nested directory symlinks; stage the same image set.
    for parent, directories, names in os.walk(directory, followlinks=True):
        parent = Path(parent)
        ancestors = {p.resolve() for p in (parent, *parent.parents) if p.is_relative_to(directory)}
        if any((parent / name).resolve() in ancestors for name in directories):
            raise ValueError(f"Directory cycle in staging images: {parent}")
        for name in sorted(names):
            path = parent / name
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                stat = path.stat()
                files[str(path.relative_to(directory))] = (stat.st_size, stat.st_mtime_ns) if metadata else stat.st_size
    return files


def _digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _target(root, path):
    """Keep every destination component under the original, resolved root."""
    if not path.is_relative_to(root):
        raise ValueError(f"Staging target escapes scratch directory: {path}")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError(f"Staging target cannot contain a symlink: {component}")
        if component == root:
            break
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Staging target escapes scratch directory: {path}")
    return path


def _save(root, path, values):
    path = _target(root, path)
    temporary = _target(root, path.with_suffix(".tmp"))
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    temporary.replace(path)


def _check_sample(source, target, name):
    if hashlib.sha256((source / name).read_bytes()).digest() != hashlib.sha256((target / name).read_bytes()).digest():
        raise RuntimeError(f"Staged checksum differs: {target / name}")


def _copy_class(root, source, target, marker):
    target = _target(root, target)
    marker = _target(root, marker)
    source_files = _images(source, metadata=True)
    expected = {name: values[0] for name, values in source_files.items()}
    if not expected:
        raise ValueError(f"Empty source class: {source}")
    target.mkdir(parents=True, exist_ok=True)
    actual = _images(target)
    if actual.keys() - expected.keys():
        raise ValueError(f"Unexpected images in staging target: {target}")
    signature = _digest(source_files)
    if marker.exists() and json.loads(marker.read_text()) == signature and actual == expected:
        _check_sample(source, target, min(expected))
        return len(expected)
    for name in expected:
        destination = _target(root, target / name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Recopy an interrupted/changed class, including same-size changed files.
        temporary = _target(root, destination.with_name(destination.name + ".stage-tmp"))
        shutil.copy2(source / name, temporary)
        temporary.replace(destination)
    if _images(target) != expected:
        raise RuntimeError(f"Staged filenames or sizes differ: {target}")
    _check_sample(source, target, min(expected))
    _save(root, marker, signature)
    return len(expected)


def stage(source, destination, *, workers=4, verify=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if workers < 1:
        raise ValueError("Staging workers must be positive")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Staging source and destination must be disjoint directories")
    classes = _classes(source)
    destination.mkdir(parents=True, exist_ok=True)
    with _target(destination, destination / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Check split/class ancestors before either reuse or any copying begins.
        for split in ("train", "val"):
            _target(destination, destination / split)
            for name in classes:
                _target(destination, destination / split / name)
        identity = {"version": 2, "source": str(source), "classes": classes}
        record = _target(destination, destination / ".source.json")
        if record.exists():
            previous = json.loads(record.read_text())
            if previous != identity:
                raise ValueError("Staging destination belongs to a different source or class mapping")
        elif any(p.name != ".stage.lock" for p in destination.iterdir()):
            raise ValueError("Refusing to stage into a nonempty unmanaged directory")
        else:
            _save(destination, record, identity)
        ready = _target(destination, destination / ".ready")
        if ready.exists() and not verify:
            result = json.loads(ready.read_text())
            if any(result.get(key) != value for key, value in identity.items()) or _classes(destination) != classes:
                raise ValueError("Completed staging identity or class mapping differs")
            # ImageNet is immutable: avoid millions of network stats at every launch.
            print(f"Reusing completed ImageNet staging: {destination}", flush=True)
            return destination
        complete = _target(destination, destination / ".complete")
        complete.mkdir(exist_ok=True)
        # An explicit audit or recovery rechecks files and completed class copies.
        ready.unlink(missing_ok=True)
        tasks = [(destination, source / split / name, destination / split / name,
                  complete / f"{split}-{name}.json") for split in ("train", "val") for name in classes]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            counts = list(pool.map(lambda task: _copy_class(*task), tasks))
        midpoint = len(classes)
        result = identity | {"train_images": sum(counts[:midpoint]), "validation_images": sum(counts[midpoint:])}
        if _classes(destination) != classes:
            raise RuntimeError("Staged class mapping differs")
        _save(destination, ready, result)
    print(f"ImageNet staging ready: {destination} ({result['train_images']:,} train, {result['validation_images']:,} val)", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="audit source/target filenames, sizes and sampled checksums")
    args = parser.parse_args()
    stage(args.source, args.destination, workers=args.workers, verify=args.verify)


if __name__ == "__main__":
    main()
