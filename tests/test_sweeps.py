import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import sweep
from codeq.config import BASE_CONFIGS, Config, load_config, recipe_name
from codeq.utils.experiments import save_json
from codeq.utils.profiles import PROFILES, PROFILE_PATHS, SELECTED_CONFIGS
from sweep import expand


def test_paper_profiles_load_fully_resolved_selected_configs():
    for name, cfg in PROFILES.items():
        defaults = asdict(type(cfg)())
        model = "vgg7" if cfg.model == "vgg7_hidden_bn" else cfg.model
        mode = "mp" if cfg.learn_bits else f"w{cfg.w_bits}"
        assert name == f"{model}_{cfg.dataset}_{mode}"
        values = json.loads(PROFILE_PATHS[name].read_text())
        values["seed"] = values.pop("seeds")[0]
        expected_fields = set(defaults) - {"prune_uniform_temperature"}
        assert set(values) == expected_fields, name
        assert asdict(cfg) == defaults | values, name


@pytest.mark.parametrize("dataset,count", [(None, 2), ("cifar10", 1), ("imagenet", 1)])
def test_mixed_dataset_planning_needs_no_training_dependencies(tmp_path, dataset, count):
    root = Path(__file__).parents[1]
    out = tmp_path / "runs"
    spec = tmp_path / "mixed.json"
    save_json(spec, {"base": ["resnet20", "deit_tiny"], "seeds": [42]})
    command = [sys.executable, "-S", str(root / "sweep.py"), "run", str(spec),
               "--out_dir", str(out), "--dry-run"]
    if dataset is not None:
        command += ["--dataset", dataset]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    trials = json.loads(result.stdout)["trials"]
    assert len(trials) == count
    assert all(dataset is None or trial["config"]["dataset"] == dataset for trial in trials)
    assert not out.exists()


@pytest.mark.parametrize("directory", [SELECTED_CONFIGS, SELECTED_CONFIGS.parent / "ablations"])
def test_retained_recipes_have_plain_names_and_only_training_settings(directory):
    recipes = list(directory.glob("*.json"))
    assert recipes
    assert not list(directory.glob("*.selection.json"))
    for recipe in recipes:
        values = json.loads(recipe.read_text())
        assert not any(token in recipe.stem for token in ("_acc", "_f1", "_bops"))
        expected_fields = (set(asdict(type(load_config(recipe))())) - {"seed", "prune_uniform_temperature"}) | {"seeds"}
        assert set(values) == expected_fields


@pytest.mark.parametrize("spec", sorted((Path(__file__).parents[1] / "sweeps").rglob("*.json")), ids=lambda path: path.name)
def test_shared_sweeps_leave_wandb_account_to_runtime(spec):
    assert all(not cfg.wandb_entity for _, cfg in expand(spec)), spec.name


def test_sweep_grid_and_relative_reproduction_configs(tmp_path):
    spec = tmp_path / "sweep.json"
    save_json(spec, {"base": "resnet20", "grid": {"dz_weight_decay": [0.01, 0.03]}, "seeds": [42, 43]})
    trials = expand(spec, data_dir="/cluster/imagenet")
    assert len(trials) == 4
    assert {(cfg.seed, cfg.dz_weight_decay) for _, cfg in trials} == {(s, d) for s in [42, 43] for d in [0.01, 0.03]}
    folder = tmp_path / "selected"
    folder.mkdir()
    save_json(folder / "recipe.json", asdict(trials[0][1]))
    save_json(spec, {"configs": ["selected/recipe.json"], "seeds": [44]})
    assert expand(spec)[0][1] == replace(trials[0][1], seed=44)
    save_json(spec, {"configs": [{"path": "selected/recipe.json", "seeds": [43]}], "seeds": [44]})
    assert expand(spec)[0][1] == replace(trials[0][1], seed=43)
    save_json(spec, {"base": "simplevit", "grid": {"dz_weight_decay": [0.01, 0.03]}, "seeds": [42]})
    assert [cfg for _, cfg in expand(spec)] == [replace(BASE_CONFIGS["simplevit"], dz_weight_decay=d) for d in [0.01, 0.03]]


def test_explicit_cases_keep_fields_together_across_bases_seeds_and_runtime_overrides(tmp_path):
    spec = tmp_path / "cases.json"
    save_json(spec, {
        "base": ["resnet20", "simplevit"], "seeds": [42, 43],
        "overrides": {"weight_decay": 0., "lr": .02},
        "cases": [{"w_bits": 4, "lr": .01}, {"w_bits": 8, "lr": .03}],
    })
    trials = expand(spec, data_dir="/cluster/data")
    assert trials == [(f"{name}_cifar10_w{bits}", replace(BASE_CONFIGS[name], weight_decay=0., lr=lr, w_bits=bits,
                                    seed=seed, data_dir="/cluster/data"))
                      for name in ("resnet20", "simplevit") for bits, lr in ((4, .01), (8, .03))
                      for seed in (42, 43)]
    assert all(cfg.lr == .1 for _, cfg in expand(spec, lr=.1))


@pytest.mark.parametrize("spec", [
    [],
    {"base": "resnet20", "grid": {"unknown": [1]}},
    {"base": "resnet20", "grid": {"lr": []}},
    {"base": "resnet20", "seeds": [42, 42]},
    {"base": "resnet20", "seeds": [True]},
    {"base": "resnet20", "overrides": {"dataset": "imagenet"}},
    {"base": "simplevit", "profile": "r20_dense"},
    {"base": "unknown"},
    {"configs": [{"path": "unused.json", "unknown": 1}]},
    {"base": "resnet20", "cases": []},
    {"base": "resnet20", "cases": {}},
    {"base": "resnet20", "cases": [True]},
    {"base": "resnet20", "cases": [{"seed": 42}]},
    {"base": "resnet20", "cases": [{"unknown": 1}]},
    {"base": "resnet20", "cases": [{}], "grid": {}},
])
def test_invalid_sweeps_fail_before_running(tmp_path, spec):
    path = tmp_path / "bad.json"
    save_json(path, spec)
    with pytest.raises(ValueError):
        expand(path)




def test_named_profile_uses_the_sweep_seed_override(tmp_path):
    name = "resnet20_cifar10_mp"
    spec = tmp_path / "reproduce.json"
    save_json(spec, {"profile": name, "seeds": [42, 43]})
    assert expand(spec) == [(name, replace(PROFILES[name], seed=seed)) for seed in (42, 43)]








@pytest.mark.parametrize("recipe", sorted(
    path for path in (Path(__file__).parents[1] / "configs").rglob("*.json")
), ids=lambda path: path.stem)
def test_recipe_seed_lists_are_canonical_and_direct_replay_needs_no_training_dependencies(recipe, tmp_path):
    values = json.loads(recipe.read_text())
    if recipe.parent in (SELECTED_CONFIGS, SELECTED_CONFIGS.parent / "ablations"):
        expected_fields = (set(asdict(type(load_config(recipe))())) - {"seed", "prune_uniform_temperature"}) | {"seeds"}
        assert set(values) == expected_fields
    result = subprocess.run([sys.executable, "-S", str(Path(__file__).parents[1] / "sweep.py"),
                             "run", "--config", str(recipe), "--out_dir", str(tmp_path / "runs"), "--dry-run"],
                            check=True, capture_output=True, text=True)
    trials = json.loads(result.stdout)["trials"]
    assert [trial["config"]["seed"] for trial in trials] == values["seeds"]
    assert {trial["profile"] for trial in trials} == {recipe_name(recipe)}
    assert all(trial["config"]["init_theta_dz"] == trial["config"]["init_theta_bit"] == .995 for trial in trials)
    assert not (tmp_path / "runs").exists()


def test_recipe_seed_inheritance_and_explicit_override_precedence(tmp_path):
    cfg = tmp_path / "recipe.json"
    values = asdict(Config()); values.pop("seed")
    save_json(cfg, values | {"seeds": [11, 22, 33]})
    spec = tmp_path / "plan.json"
    save_json(spec, {"configs": ["recipe.json"]})
    assert [c.seed for _, c in expand(spec)] == [11, 22, 33]
    save_json(spec, {"configs": ["recipe.json"], "seeds": [44]})
    assert [c.seed for _, c in expand(spec)] == [44]
    save_json(spec, {"configs": [{"path": "recipe.json", "seeds": [55]}], "seeds": [44]})
    assert [c.seed for _, c in expand(spec)] == [55]


def test_paper_profile_inherits_its_recorded_seeds(tmp_path):
    name = next(iter(PROFILES))
    spec = tmp_path / "plan.json"
    save_json(spec, {"profile": name})
    values = json.loads(PROFILE_PATHS[name].read_text())
    assert [cfg.seed for _, cfg in expand(spec)] == values["seeds"]


@pytest.mark.parametrize("plan", sorted((Path(__file__).parents[1] / "sweeps/main").rglob("*.json")), ids=lambda p: p.stem)
def test_retained_plans_replay_canonical_configs_and_seeds_without_training_dependencies(plan, tmp_path):
    out = tmp_path / "runs"
    result = subprocess.run([sys.executable, "-S", str(Path(__file__).parents[1] / "sweep.py"), "run", str(plan),
                             "--out_dir", str(out), "--dry-run"], check=True, capture_output=True, text=True)
    expected = []
    for entry in json.loads(plan.read_text())["configs"]:
        path = (plan.parent / entry).resolve()
        values = json.loads(path.read_text())
        values.setdefault("prune_uniform_temperature", 20.0)
        for seed in values.pop("seeds"):
            expected.append({"profile": recipe_name(path), "config": values | {"seed": seed, "out_dir": str(out)}, "status": "pending"})
    assert json.loads(result.stdout)["trials"] == expected
    assert not out.exists()
