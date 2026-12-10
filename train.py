import argparse
from dataclasses import fields, replace
from pathlib import Path

from codeq.config import load_config, recipe_name, BASE_CONFIGS, IMAGENET_CONFIGS, Config
from codeq.models.registry import get_model_spec
from codeq.utils.profiles import PROFILES


def as_bool(value):
    if value.lower() not in ("1", "true", "yes", "0", "false", "no"):
        raise argparse.ArgumentTypeError("Expected true or false")
    return value.lower() in ("1", "true", "yes")


def vision_recipes(recipes):
    return {name: cfg for name, cfg in recipes.items() if get_model_spec(cfg).backend != "transformers"}


def parse(*, imagenet=False):
    bases = vision_recipes(IMAGENET_CONFIGS if imagenet else BASE_CONFIGS)
    profiles = vision_recipes(PROFILES)

    def vision_name(name):
        cfg = BASE_CONFIGS.get(name, PROFILES.get(name))
        if cfg is not None and get_model_spec(cfg).backend == "transformers":
            raise argparse.ArgumentTypeError("BERT/SQuAD recipes use python -m llm")
        return name

    parser = argparse.ArgumentParser(description="Train ImageNet with an explicit input backend." if imagenet
                                     else "Train a base recipe, paper profile, or saved config.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base", type=vision_name, choices=sorted(bases), help="starting vision recipe for exploration")
    source.add_argument("--profile", type=vision_name, choices=sorted(profiles), help="frozen vision paper configuration")
    source.add_argument("--config", type=Path, help="replay a saved config as a new run")
    source.add_argument("--resume", type=Path, help="resume a run directory or its last.pt checkpoint")
    parser.add_argument("--list", action="store_true", help="print paper profiles and their settings")
    for f in fields(Config):
        kind = f.type
        parser.add_argument(f"--{f.name}", type=as_bool if kind is bool else kind, default=None)
    args = parser.parse_args()
    if not args.list and not any((args.base, args.profile, args.config, args.resume)):
        parser.error("Choose --base, --profile, --config, or --resume")
    return args


def changes(cfg):
    default = Config()
    return {f.name: getattr(cfg, f.name) for f in fields(Config) if getattr(cfg, f.name) != getattr(default, f.name)}


def main(*, imagenet=False):
    args = parse(imagenet=imagenet)
    if args.list:
        profiles = vision_recipes(PROFILES)
        if not profiles:
            print("No paper profiles selected yet. Use --base to explore or --config to replay a saved recipe.")
        for name, cfg in profiles.items():
            print(f"{name:22s} " + " ".join(f"{k}={v}" for k, v in changes(cfg).items()))
        return
    overrides = {f.name: getattr(args, f.name) for f in fields(Config) if getattr(args, f.name) is not None}
    if args.resume:
        directory = args.resume if args.resume.is_dir() else args.resume.parent
        cfg, profile = load_config(directory / "config.json"), None
    elif args.config:
        cfg, profile = load_config(args.config), recipe_name(args.config)
    elif args.base:
        bases = IMAGENET_CONFIGS if imagenet else BASE_CONFIGS
        cfg, profile = bases[args.base], None
    else:
        cfg, profile = PROFILES[args.profile], args.profile
    cfg = replace(cfg, **overrides)
    if get_model_spec(cfg).backend == "transformers":
        raise SystemExit("BERT/SQuAD recipes use python -m llm, including --config and --resume")
    if imagenet and (cfg.dataset != "imagenet" or not cfg.imagenet_backend):
        raise SystemExit("Use an ImageNet config with --imagenet_backend dali or pytorch")
    from codeq.train import run

    result = run(cfg, profile, resume=args.resume)
    print({key: result[key] for key in ("run_dir", "top1", "bops", "sparsity", "mean_bits")})


if __name__ == "__main__":
    main()
