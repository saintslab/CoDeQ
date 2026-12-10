"""Run training recipes locally."""
import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

from codeq.config import BASE_CONFIGS, config_from_dict, default_recipe_name, load_recipe, recipe_name, seeds_for, validate
from codeq.utils.experiments import new_directory, run_trial, save_json
from codeq.models.registry import MODELS
from codeq.utils.profiles import PROFILES, PROFILE_PATHS


def expand(path, *, config=False, **overrides):
    path = Path(path)
    if config:
        cfg, seeds = load_recipe(path)
        name = recipe_name(path)
        trials = [(name, replace(cfg, seed=seed, **overrides)) for seed in seeds]
        for _, trial in trials:
            validate(trial)
        return trials
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict) or spec.keys() - {"base", "profile", "configs", "grid", "cases", "seeds", "overrides"}:
        raise ValueError("Unknown sweep fields")
    if sum(key in spec for key in ("base", "profile", "configs")) != 1:
        raise ValueError("A sweep needs exactly one of base, profile, or configs")
    seeds = seeds_for(spec["seeds"]) if "seeds" in spec else None
    if "base" in spec or "profile" in spec:
        key = "base" if "base" in spec else "profile"
        recipes = BASE_CONFIGS if key == "base" else PROFILES
        names = [spec[key]] if isinstance(spec[key], str) else spec[key]
        if not isinstance(names, list) or not names or any(not isinstance(name, str) or name not in recipes for name in names):
            raise ValueError(f"Unknown {key}: {spec[key]!r}")
        bases = []
        for name in names:
            saved_seeds = load_recipe(PROFILE_PATHS[name])[1] if key == "profile" and seeds is None else [recipes[name].seed]
            bases.append((name, recipes[name], seeds if seeds is not None else saved_seeds))
    else:
        if not isinstance(spec["configs"], list) or not spec["configs"]:
            raise ValueError("configs must be a nonempty list of JSON config paths")
        bases = []
        for entry in spec["configs"]:
            if isinstance(entry, str):
                entry = {"path": entry}
            if not isinstance(entry, dict) or entry.keys() - {"path", "seeds"} or not isinstance(entry.get("path"), str):
                raise ValueError("Each config must be a path or an object containing path and optional seeds")
            config_path = path.parent / entry["path"]
            cfg, saved_seeds = load_recipe(config_path)
            trial_seeds = seeds_for(entry["seeds"]) if "seeds" in entry else seeds if seeds is not None else saved_seeds
            bases.append((recipe_name(config_path), cfg, trial_seeds))
    grid = spec.get("grid", {})
    if "cases" in spec and "grid" in spec:
        raise ValueError("Choose either grid or cases")
    if not isinstance(grid, dict) or "seed" in grid or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("grid must map config fields to nonempty lists; use seeds for random seeds")
    fixed = spec.get("overrides", {})
    if not isinstance(fixed, dict) or "seed" in fixed:
        raise ValueError("overrides must be an object; use seeds for random seeds")
    keys = sorted(grid)
    cases = spec.get("cases", [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))])
    if (not isinstance(cases, list) or not cases
            or any(not isinstance(case, dict) or "seed" in case for case in cases)):
        raise ValueError("cases must be a nonempty list of config overrides; use seeds for random seeds")
    trials = []
    for name, base, trial_seeds in bases:
        for case in cases:
            for seed in trial_seeds:
                settings = asdict(base) | fixed | case | {"seed": seed} | overrides
                cfg = config_from_dict(settings)
                validate(cfg)
                trials.append((default_recipe_name(cfg) if "base" in spec else name, cfg))
    return trials


def filter_dataset(trials, dataset):
    selected = [(name, cfg) for name, cfg in trials if dataset is None or cfg.dataset == dataset]
    if not selected:
        raise ValueError(f"No trials match dataset {dataset!r}")
    return selected


def run_sweep(args):
    overrides = {k: v for k, v in {"data_dir": args.data_dir, "out_dir": args.out_dir}.items() if v is not None}
    trials = filter_dataset(expand(args.config or args.spec, config=args.config is not None, **overrides), args.dataset)
    manifest = {"input": str((args.config or args.spec).resolve()), "trials": [
        {"profile": name, "config": asdict(cfg), "status": "pending"} for name, cfg in trials
    ]}
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    out = new_directory(Path(args.out_dir or "runs") / "sweeps", recipe_name(args.config or args.spec))
    save_json(out / "manifest.json", manifest)
    print(f"Sweep: {out} ({len(trials)} runs)", flush=True)
    for trial, (name, cfg) in zip(manifest["trials"], trials):
        result = run_trial(cfg, name)
        trial.update(status="complete", run_dir=result["run_dir"])
        save_json(out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="run a grid or a list of saved configs")
    runner.add_argument("spec", type=Path, nargs="?")
    runner.add_argument("--config", type=Path, help="run all recorded seeds of one saved recipe")
    runner.add_argument("--data_dir")
    runner.add_argument("--out_dir")
    runner.add_argument("--dry-run", action="store_true")
    runner.add_argument("--dataset", choices=sorted({spec.dataset for spec in MODELS.values()}), help="run only this dataset from a mixed manifest")
    args = parser.parse_args()
    if bool(args.spec) == bool(args.config):
        parser.error("Choose a sweep spec or --config")
    run_sweep(args)


if __name__ == "__main__":
    main()
