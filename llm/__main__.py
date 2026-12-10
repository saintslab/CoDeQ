"""Run one BERT seed; sweep.py replays every recorded recipe seed."""
import argparse
from dataclasses import fields, replace
from pathlib import Path

from codeq.config import BASE_CONFIGS, BertConfig, load_config, recipe_name
from codeq.utils.profiles import PROFILES


def as_bool(value):
    if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
        raise argparse.ArgumentTypeError("Expected true or false")
    return value.lower() in ("true", "1", "yes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", choices=[name for name, cfg in BASE_CONFIGS.items() if isinstance(cfg, BertConfig)])
    source.add_argument("--profile", choices=[name for name, cfg in PROFILES.items() if isinstance(cfg, BertConfig)])
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path, help="run directory or last.pt from this implementation")
    for field in fields(BertConfig):
        parser.add_argument(f"--{field.name}", type=as_bool if field.type is bool else field.type, default=None)
    args = parser.parse_args()
    if args.resume:
        directory = args.resume if args.resume.is_dir() else args.resume.parent
        cfg, profile = load_config(directory / "config.json"), None
    elif args.config:
        cfg, profile = load_config(args.config), recipe_name(args.config)
    elif args.profile:
        cfg, profile = PROFILES[args.profile], args.profile
    else:
        cfg, profile = BASE_CONFIGS[args.base], None
    cfg = replace(cfg, **{field.name: getattr(args, field.name) for field in fields(BertConfig)
                          if getattr(args, field.name) is not None})
    from llm.train import run

    result = run(cfg, profile, resume=args.resume)
    print({key: result[key] for key in ("run_dir", "f1", "exact_match", "bops", "sparsity", "mean_bits")})


if __name__ == "__main__":
    main()
