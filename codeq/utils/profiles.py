"""Paper profiles, loaded from their canonical frozen JSON configs."""
from pathlib import Path

from codeq.config import load_config, recipe_name

SELECTED_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "selected"
PROFILE_PATHS = {}
for path in sorted(SELECTED_CONFIGS.glob("*.json")):
    name = recipe_name(path)
    if name in PROFILE_PATHS:
        raise ValueError(f"Two selected configs use the recipe name {name!r}")
    PROFILE_PATHS[name] = path

PROFILES = {name: load_config(path) for name, path in PROFILE_PATHS.items()}
