import json
import random
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import train as cli
import sweep
from codeq import train, quantization
from codeq.utils import metrics
from codeq.config import config_key, default_recipe_name, load_config, BASE_CONFIGS, Config
from codeq.utils.experiments import load_checkpoint, read_run, save_json
from codeq.utils.profiles import PROFILES, PROFILE_PATHS


def test_unique_runs_and_cli_config_replay(tiny_run, monkeypatch):
    first = train.run(tiny_run, "trial")
    original = Path(first["run_dir"]) / "config.json"
    original_bytes = original.read_bytes()
    second = train.run(tiny_run, "trial")
    assert first["run_dir"] != second["run_dir"]
    assert original.parent.name.startswith(f"seed_{tiny_run.seed}_")
    assert original.read_bytes() == original_bytes
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(original), "--seed", "43"])
    cli.main()
    replay = list((Path(tiny_run.out_dir) / "trial").glob("seed_43_*/config.json"))
    assert len(replay) == 1
    assert load_config(replay[0]) == replace(tiny_run, seed=43)


@pytest.mark.parametrize("name", ["vgg7_cifar10_mp", "bert_base_squad_w4"])
def test_training_cli_uses_the_same_recipe_for_profile_and_config_file(name, monkeypatch):
    from llm import __main__ as bert_cli

    cli_module, trainer = (bert_cli, "llm.train") if name == "bert_base_squad_w4" else (cli, "codeq.train")
    calls = []

    def record(cfg, profile, resume):
        calls.append((profile, cfg, resume))
        return dict.fromkeys(("run_dir", "top1", "f1", "exact_match", "bops", "sparsity", "mean_bits"))

    monkeypatch.setitem(sys.modules, trainer, MagicMock(run=record))
    for flag, value in (("--profile", name), ("--config", str(PROFILE_PATHS[name]))):
        monkeypatch.setattr(sys, "argv", ["train", flag, value])
        cli_module.main()
    assert calls == [(name, PROFILES[name], None)] * 2


def test_final_weight_diagnostics_preserve_training_and_are_saved_with_the_final_checkpoint(tiny_run, wandb_calls):
    cfg = replace(tiny_run, learn_bits=False, quantizer_variant="deadzone_clamped")
    reference = train.run(cfg, "reference")
    diagnosed = train.run(replace(cfg, quantization_diagnostics=True, wandb=True), "diagnosed")
    _, a = load_checkpoint(reference["run_dir"])
    _, b = load_checkpoint(diagnosed["run_dir"])
    assert all(torch.equal(a["model"][name], b["model"][name]) for name in a["model"])
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    assert all(reference[key] == diagnosed[key] for key in ("top1", "bops", "sparsity", "train_loss"))
    out = Path(diagnosed["run_dir"])
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert "weight_diagnostics" not in rows[0] and "weight_diagnostics" in rows[-1]
    assert b["metrics"]["weight_diagnostics"] == rows[-1]["weight_diagnostics"]
    logged = next(iter(wandb_calls[0].values()))
    assert "quantizer/nnz_mse" not in logged.rows[0]
    assert logged.rows[-1]["quantizer/nnz_mse"] == rows[-1]["weight_diagnostics"]["nonzero_weight_error"]["mse"]
    assert logged.rows[-1]["quantizer/missing_nonzero_levels"] == rows[-1]["weight_diagnostics"]["mean_missing_nonzero_levels"]


def test_base_cli_does_not_register_an_exploratory_run_as_a_paper_profile(tiny_run, monkeypatch):
    registered = set(PROFILES)
    monkeypatch.setattr(sys, "argv", ["train.py", "--base", "simplevit", "--method", "dense", "--epochs", "1",
                                      "--batch_size", "2", "--workers", "0", "--device", "cpu", "--out_dir", tiny_run.out_dir])
    cli.main()
    saved = next((Path(tiny_run.out_dir) / "simplevit_cifar10_dense").glob("*/config.json"))
    assert load_config(saved) == replace(BASE_CONFIGS["simplevit"], method="dense", epochs=1, batch_size=2,
                                        workers=0, device="cpu", out_dir=tiny_run.out_dir)
    assert set(PROFILES) == registered


@pytest.mark.parametrize("settings", [
    {"lr": -1.0}, {"dz_weight_decay": -0.1}, {"grad_clip": -1.0},
    {"warmup_epochs": -1}, {"warmup_epochs": 1}, {"schedule": "warmup_cosine_step", "warmup_epochs": 3},
    {"min_lr_ratio": 1.1}, {"label_smoothing": 1.1}, {"drop_path": 1.0},
    {"act_quantizer": "unknown"}, {"act_signed": "unknown"}, {"act_quantizer": "lsq", "act_bits": 1},
])
def test_invalid_training_settings_fail_before_creating_a_run(tiny_run, monkeypatch, tmp_path, settings):
    monkeypatch.setattr(train.data, "loaders", lambda cfg: pytest.fail("Invalid settings reached data loading"))
    with pytest.raises(ValueError):
        train.run(replace(tiny_run, **settings))
    assert not list(tmp_path.iterdir())


@pytest.fixture
def wandb_calls(monkeypatch):
    import wandb

    sessions, calls, control = {}, [], {"fail_log": False}

    def disturb_rng():
        random.random(), np.random.random(), torch.rand(())

    def init(**kwargs):
        disturb_rng()
        calls.append(kwargs)
        key = (kwargs["entity"], kwargs["project"], kwargs["id"])
        if key not in sessions:
            logged = MagicMock(summary={}, step=0, rows=[])
            logged.__enter__.return_value = logged

            def log(row, step, commit):
                disturb_rng()
                assert commit
                if control["fail_log"]:
                    control["fail_log"] = False
                    raise RuntimeError("simulated logging interruption")
                logged.rows.append(row)
                logged.step = step + 1
                logged.summary.update(row)

            logged.log.side_effect = log
            sessions[key] = logged
        return sessions[key]

    monkeypatch.setattr(wandb, "init", init)
    return sessions, calls, control


@pytest.mark.parametrize("entity", ["", "owner"])
def test_wandb_logs_compact_epochs_without_changing_training(tiny_run, wandb_calls, monkeypatch, entity):
    monkeypatch.setenv("WANDB_ENTITY", "runtime-team")
    cfg = replace(tiny_run, quantizer_variant="deadzone_clamped")
    expected = train.run(cfg)
    logged_cfg = replace(cfg, wandb=True, wandb_project="sweep", wandb_entity=entity)
    result = train.run(logged_cfg)
    sessions, calls, _ = wandb_calls
    logged = next(iter(sessions.values()))
    assert [row["epoch"] for row in logged.rows] == [1, 2]
    for row in logged.rows:
        assert {"train_loss", "top1", "bops", "sparsity", "train_seconds", "evaluation_seconds",
                "lr/dz", "quantizer/retained_fraction/min", "quantizer/retained_fraction/max",
                "quantizer/zero_layers"} <= row.keys()
        assert len(row) < 25 and all(isinstance(value, (int, float)) for value in row.values())
    assert logged.summary["complete"] and logged.summary["final_top1"] == result["top1"]
    assert logged.summary["final_bops"] == result["bops"]
    assert calls[0]["group"] == Path(result["run_dir"]).parent.name
    assert calls[0]["name"] == f"{calls[0]['group']}/{calls[0]['id']}"
    assert calls[0]["entity"] == (entity or None)
    assert calls[0]["config"]["wandb_entity"] == entity
    assert load_config(Path(result["run_dir"]) / "config.json").wandb_entity == entity
    assert calls[0]["dir"] == result["run_dir"]
    assert calls[0]["resume"] == "allow"
    assert config_key(cfg) == config_key(logged_cfg)
    _, a = load_checkpoint(expected["run_dir"])
    _, b = load_checkpoint(result["run_dir"])
    assert without_timing(a["metrics"]) == without_timing(b["metrics"])
    assert all(torch.equal(a["model"][name], b["model"][name]) for name in a["model"])
    train.run(replace(logged_cfg, seed=43))
    assert calls[0]["group"] == calls[1]["group"]
    assert calls[0]["id"] != calls[1]["id"]


@pytest.mark.parametrize("fail_logging", [False, True])
def test_wandb_resume_keeps_id_and_recovers_unlogged_checkpoint(tiny_run, wandb_calls, monkeypatch, fail_logging):
    sessions, calls, control = wandb_calls
    cfg = replace(tiny_run, wandb=True)
    original = train.train_epoch
    count = 0

    def interrupted(*args):
        nonlocal count
        count += 1
        if count == 2 and not fail_logging:
            raise RuntimeError("simulated training interruption")
        return original(*args)

    monkeypatch.setattr(train, "train_epoch", interrupted)
    control["fail_log"] = fail_logging
    with pytest.raises(RuntimeError, match="simulated"):
        train.run(cfg)
    out = next((Path(cfg.out_dir) / default_recipe_name(cfg)).iterdir())
    logged = next(iter(sessions.values()))
    assert not logged.summary["complete"]
    assert logged.__exit__.call_args.args[0] is RuntimeError
    train.run(cfg, resume=out)
    assert calls[0]["id"] == calls[1]["id"]
    assert [row["epoch"] for row in logged.rows] == [1, 2]
    assert logged.summary["complete"]


@pytest.mark.parametrize("failure", ["loss", "validation", "metrics"])
def test_nonfinite_epoch_preserves_last_good_checkpoint(tiny_run, monkeypatch, failure):
    original, measure = train.train_epoch, train.metrics.measure
    before, calls = {}, 0

    def unhealthy(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            out = next((Path(tiny_run.out_dir) / default_recipe_name(tiny_run)).iterdir())
            before.update({name: (out / name).read_bytes()
                           for name in ("last.pt", "best.pt", "history.jsonl", "summary.json")})
        loss = original(*args)
        if calls == 2 and failure == "validation":
            with torch.no_grad():
                next(args[0].parameters()).fill_(float("nan"))
        return float("nan") if calls == 2 and failure == "loss" else loss

    def unhealthy_metrics(*args):
        result = measure(*args)
        return result | {"bops": float("inf")} if calls == 2 and failure == "metrics" else result

    monkeypatch.setattr(train, "train_epoch", unhealthy)
    monkeypatch.setattr(train.metrics, "measure", unhealthy_metrics)
    with pytest.raises((FloatingPointError, ValueError)):
        train.run(tiny_run)
    out = next((Path(tiny_run.out_dir) / default_recipe_name(tiny_run)).iterdir())
    assert load_checkpoint(out)[1]["epoch"] == 1
    assert all((out / name).read_bytes() == value for name, value in before.items())
    monkeypatch.setattr(train, "train_epoch", original)
    monkeypatch.setattr(train.metrics, "measure", measure)
    assert train.run(tiny_run, resume=out)["epoch"] == 2


@pytest.mark.parametrize("split", ["train", "validation"])
def test_empty_loaders_fail_before_building_the_model(tiny_run, monkeypatch, split):
    full, _ = train.data.loaders(tiny_run)
    empty = DataLoader(full.dataset, batch_size=8, drop_last=True)
    monkeypatch.setattr(train.data, "loaders", lambda cfg: (empty, full) if split == "train" else (full, empty))
    monkeypatch.setattr(train.models, "build", lambda cfg: pytest.fail("Empty data reached model construction"))
    with pytest.raises(ValueError, match="at least one batch"):
        train.run(tiny_run)


@pytest.mark.parametrize("workers,schedule,variant,min_lr_ratio,act_quantizer", [
    (0, "cosine_epoch", "deadzone_clamped", 0.0, "minmax"), (1, "cosine_epoch", "deadzone_clamped", 0.0, "minmax"),
    (0, "warmup_cosine_step", "deadzone_clamped", 0.0, "minmax"),
    (0, "cosine_epoch", "deadzone_clamped", 0.2, "minmax"), (0, "cosine_epoch", "deadzone_clamped", 0.0, "lsq"),
    (0, "cosine_epoch", "magnitude_uniform_sigmoid", 0.0, "minmax"),
])
def test_interrupted_resume_matches_uninterrupted_run(tiny_run, monkeypatch, workers, schedule, variant, min_lr_ratio, act_quantizer):
    cfg = replace(tiny_run, workers=workers, quantizer_variant=variant, min_lr_ratio=min_lr_ratio)
    if variant == "magnitude_uniform_sigmoid":
        cfg = replace(cfg, learn_bits=False, prune_uniform_temperature=7.)
    if act_quantizer == "lsq":
        cfg = replace(cfg, act_quantizer="lsq", input_act_bits=8, act_bits=4)
    if schedule == "warmup_cosine_step":
        cfg = replace(cfg, schedule=schedule, optimizer="adamw", warmup_epochs=1, accum_steps=2)
    expected = train.run(cfg, "whole")
    original = train.train_epoch
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated preemption")
        return original(*args)

    monkeypatch.setattr(train, "train_epoch", interrupted)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        train.run(cfg, "interrupted")
    out = next((Path(cfg.out_dir) / "interrupted").iterdir())
    with (out / "history.jsonl").open("a") as history:
        history.write('{"epoch": 2')
    monkeypatch.setattr(train, "train_epoch", original)
    resumed = train.run(cfg, resume=out)
    _, a = load_checkpoint(Path(expected["run_dir"]) / "last.pt")
    _, b = load_checkpoint(out)
    assert resumed["run_dir"] == str(out)
    assert a["epoch"] == b["epoch"] == 2
    assert without_timing(a["metrics"]) == without_timing(b["metrics"])
    assert without_timing(a["best"]) == without_timing(b["best"])
    assert a["scheduler"] == b["scheduler"]
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    assert [json.loads(line)["epoch"] for line in (out / "history.jsonl").read_text().splitlines()] == [1, 2]


def test_best_and_last_checkpoints_are_distinct(tiny_run, monkeypatch):
    scores = iter([(80.0, 90.0), (75.0, 85.0)])
    monkeypatch.setattr(train, "evaluate", lambda *args: next(scores))
    result = train.run(tiny_run)
    out = Path(result["run_dir"])
    _, best = load_checkpoint(out / "best.pt")
    _, last = load_checkpoint(out)
    assert best["epoch"] == 1 and last["epoch"] == 2
    assert best["metrics"]["top1"] == result["best"]["top1"] == 80
    assert last["metrics"]["top1"] == 75
    assert all(key in last for key in ("config", "optimizer", "scheduler", "rng"))
    assert json.loads((out / "summary.json").read_text())["complete"]
    save_json(out / "summary.json", {"complete": False})
    train.run(tiny_run, resume=out)
    assert json.loads((out / "summary.json").read_text())["complete"]
    with pytest.raises(ValueError, match="cannot change training settings"):
        train.run(replace(tiny_run, lr=0.2), resume=out)


@pytest.mark.parametrize("density", ["empirical", "retained_span"])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("backward", ["ste", "adjacent"])
def test_joint_bop_cost_resume_preserves_state_and_updates(tiny_run, monkeypatch, density, detach, backward):
    cfg = replace(tiny_run, bop_cost_lambda=2., bop_cost_detach_weights=detach, accum_steps=2,
                  bop_cost_density=density, bit_backward=backward)
    expected = train.run(cfg, "cost-whole")
    original = train.train_epoch
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("cost preemption")
        return original(*args, **kwargs)

    monkeypatch.setattr(train, "train_epoch", interrupted)
    with pytest.raises(RuntimeError, match="cost preemption"):
        train.run(cfg, "cost-interrupted")
    out = next((Path(cfg.out_dir) / "cost-interrupted").iterdir())
    first = load_checkpoint(out)[1]
    assert first["epoch"] == 1 and "resource_cost" in first
    cost_state = {name: value.clone() for name, value in first["resource_cost"].items()}
    assert ("temperatures" in cost_state) == (density == "empirical")
    monkeypatch.setattr(train, "train_epoch", original)
    resumed = train.run(cfg, resume=out)
    whole = load_checkpoint(expected["run_dir"])[1]
    recovered = load_checkpoint(out)[1]
    assert without_timing(whole["metrics"]) == without_timing(recovered["metrics"])
    assert all(torch.equal(whole["model"][name], recovered["model"][name]) for name in whole["model"])
    assert all(torch.equal(recovered["resource_cost"][name], value) for name, value in cost_state.items())
    assert 0 < resumed["soft_bops"] < 100
    assert resumed["resource_penalty"] == pytest.approx(cfg.bop_cost_lambda * resumed["soft_bops"] / 100)


def test_sweep_cli_replays_saved_seeds_and_reports_final_epoch(tiny_run, tmp_path, monkeypatch):
    recipe = tmp_path / "recipe.json"
    cfg = replace(tiny_run, epochs=2)
    values = asdict(cfg)
    values.pop("seed")
    save_json(recipe, values | {"seeds": [42, 43]})
    original_recipe = recipe.read_bytes()
    out = tmp_path / "runs"
    scores = iter([(99., 100.), (80., 100.), (98., 100.), (82., 100.)])
    monkeypatch.setattr(train, "evaluate", lambda *args: next(scores))
    arguments = ["sweep.py", "run", "--config", str(recipe), "--out_dir", str(out)]
    monkeypatch.setattr(sys, "argv", arguments + ["--dry-run"])
    sweep.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", arguments)
    sweep.main()
    manifest = json.loads(next((out / "sweeps").glob("*/manifest.json")).read_text())
    assert [trial["status"] for trial in manifest["trials"]] == ["complete", "complete"]
    assert [trial["config"]["seed"] for trial in manifest["trials"]] == [42, 43]
    for trial, final_top1, best_top1 in zip(manifest["trials"], (80., 82.), (99., 98.)):
        directory = Path(trial["run_dir"])
        loaded, summary, history = read_run(directory)
        assert (directory / "last.pt").exists()
        assert loaded.seed == trial["config"]["seed"]
        assert len(history) == loaded.epochs == 2
        assert summary["epoch"] == 2 and summary["complete"]
        assert summary["top1"] == history[-1]["top1"] == final_top1
        assert summary["best"]["top1"] == best_top1
    assert recipe.read_bytes() == original_recipe


@pytest.mark.parametrize("samples", [6, 7])
def test_accumulation_handles_a_final_partial_group(samples):
    torch.manual_seed(0)
    model = nn.Linear(4, 10)
    reference = nn.Linear(4, 10)
    reference.load_state_dict(model.state_dict())
    x, y = torch.randn(samples, 4), torch.arange(samples)
    loader = DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    cfg = Config(method="dense", accum_steps=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    criterion = nn.CrossEntropyLoss()
    train.train_epoch(model, loader, optimizer, scheduler, criterion, cfg, "cpu")
    expected_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    for batch_x, batch_y in [(x[:4], y[:4]), (x[4:], y[4:])]:
        expected_optimizer.zero_grad()
        criterion(reference(batch_x), batch_y).backward()
        expected_optimizer.step()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)


def test_cuda_request_cannot_silently_fall_back(tiny_run, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        train.run(replace(tiny_run, device="cuda"), "no-cuda")
    assert not (Path(tiny_run.out_dir) / "no-cuda").exists()


@pytest.mark.parametrize("failure", [None, "bf16", "training"])
def test_gpu_checks_metadata_and_execution_use_requested_device(tmp_path, monkeypatch, failure):
    active, probes, executed = [0], [], []

    @contextmanager
    def selected(device):
        previous = active[0]
        active[0] = torch.device(device).index
        try:
            yield
        finally:
            active[0] = previous

    def supported():
        probes.append(active[0])
        return active[0] == 1 and failure != "bf16"

    def gpu_name(device):
        assert torch.device(device).index == 1
        return "selected GPU"

    def execute(cfg, *args):
        executed.append(active[0])
        assert train.metadata(cfg.device)["gpu"] == "selected GPU"
        if failure == "training":
            raise RuntimeError("test training failure")
        return {}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", selected)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    monkeypatch.setattr(torch.cuda, "get_device_name", gpu_name)
    monkeypatch.setattr(train, "_run", execute)
    cfg = Config(method="dense", device="cuda:1", precision="bf16", out_dir=str(tmp_path))
    if failure:
        with pytest.raises(RuntimeError, match="BF16" if failure == "bf16" else "test training failure"):
            train.run(cfg)
    else:
        train.run(cfg)
    assert probes == [1] and executed == ([] if failure == "bf16" else [1])
    assert active == [0]
    assert train.metadata("cpu")["gpu"] is None
    if failure == "bf16":
        assert not list(tmp_path.iterdir())


def test_cli_resume_loads_checkpoint_once_and_blocks_rewinding(tiny_run, monkeypatch):
    result = train.run(tiny_run)
    out = Path(result["run_dir"])
    original, calls = train.load_checkpoint, []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(train, "load_checkpoint", counted)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", str(out)])
    cli.main()
    assert len(calls) == 1
    assert load_checkpoint(out)[1]["metrics"]["completed_at"] == result["completed_at"]
    with pytest.raises(ValueError, match="Resume from last.pt"):
        train.run(tiny_run, resume=out / "best.pt")


@pytest.mark.parametrize("record", ["missing", "invalid", "different_versions"])
def test_resume_does_not_depend_on_informational_metadata(tiny_run, monkeypatch, record):
    original, calls = train.train_epoch, 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("preempted")
        return original(*args)

    monkeypatch.setattr(train, "train_epoch", interrupted)
    with pytest.raises(RuntimeError, match="preempted"):
        train.run(tiny_run)
    checkpoint, = (Path(tiny_run.out_dir) / default_recipe_name(tiny_run)).glob("*/last.pt")
    out = checkpoint.parent
    metadata = out / "metadata.json"
    if record == "missing":
        metadata.unlink()
    elif record == "invalid":
        metadata.write_text("not JSON")
    else:
        save_json(metadata, {"python": "different", "packages": {"torch": "different"}})
    info = train.metadata()
    monkeypatch.setattr(train, "metadata", lambda device: info | {"python": "new", "packages": {"torch": "new"}})
    monkeypatch.setattr(train, "train_epoch", original)
    result = train.run(tiny_run, resume=out)
    assert result["epoch"] == 2 and result["run_dir"] == str(out)
    assert [json.loads(line)["epoch"] for line in (out / "history.jsonl").read_text().splitlines()] == [1, 2]
    assert json.loads(metadata.read_text())["resumed_from_epoch"] == 1


def without_timing(row):
    return {key: value for key, value in row.items()
            if key not in ("train_seconds", "evaluation_seconds", "epoch_seconds", "completed_at")}


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
@pytest.mark.parametrize("implementation", ["auto", "foreach", "fused"])
def test_optimizer_implementation_keeps_parameter_groups(optimizer, implementation):
    model = nn.Linear(3, 10)
    cfg = Config(optimizer=optimizer, optimizer_impl=implementation, learn_bits=True)
    quantization.attach(model, cfg)
    actual = train.optimizer_for(model, cfg)
    assert {g["name"] for g in actual.param_groups} == {"decay", "dz", "bit"}
    model(torch.randn(2, 3)).sum().backward()
    actual.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    if implementation != "auto":
        assert actual.defaults[implementation] is True




def test_metrics_quantize_once_and_refresh_after_weight_updates():
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 10)).eval()
    quantization.attach(model, Config())
    tracker = metrics.tracker(model, torch.ones(2, 4))
    calls, handles = [0, 0], []
    for index, layer in enumerate((model[0], model[2])):
        def capture(*args, index=index):
            calls[index] += 1
        handles.append(quantization.weight_quantizer(layer).register_forward_hook(capture))
    try:
        initial = metrics.measure(model, tracker)
        assert calls == [1, 1]
        assert 0 < initial["bops"] <= 12.5 and initial["mean_bits"] == 4
        model(torch.ones(2, 4)).sum().backward()
        assert calls == [2, 2]
        assert all(layer.parametrizations.weight.original.grad is not None for layer in (model[0], model[2]))
        with torch.no_grad():
            for layer in (model[0], model[2]):
                layer.parametrizations.weight.original.zero_()
        zeroed = metrics.measure(model, tracker)
        assert calls == [3, 3]
        assert zeroed["bops"] == 0 and zeroed["sparsity"] == 100
    finally:
        for handle in handles:
            handle.remove()




@pytest.mark.parametrize("schedule", ["cosine_epoch", "warmup_cosine_step"])
def test_cosine_floor_applies_to_every_optimizer_group(schedule):
    rates = [0.1, 0.003]
    optimizer = torch.optim.SGD([{"params": [nn.Parameter(torch.ones(()))], "lr": lr} for lr in rates])
    cfg = Config(epochs=4, schedule=schedule, min_lr_ratio=0.2,
                 warmup_epochs=1 if schedule == "warmup_cosine_step" else 0)
    scheduler = train.scheduler_for(optimizer, cfg, updates_per_epoch=3)
    for _ in range(cfg.epochs * (3 if schedule == "warmup_cosine_step" else 1)):
        optimizer.step()
        scheduler.step()
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([lr * cfg.min_lr_ratio for lr in rates])




def test_eval_cache_keeps_scores_and_expires_before_training():
    model = nn.Sequential(nn.Linear(4, 10))
    quantization.attach(model, Config())
    batches = [(torch.randn(3, 4), torch.randint(10, (3,))) for _ in range(5)]
    quantizer = quantization.weight_quantizer(model[0])
    calls = []
    hook = quantizer.register_forward_hook(lambda *args: calls.append(1))
    model.eval()
    output = torch.cat([model(x) for x, _ in batches])
    labels = torch.cat([y for _, y in batches])
    pred = output.topk(5, dim=1).indices
    reference = (100 * int((pred[:, 0] == labels).sum()) / len(labels),
                 100 * int((pred == labels[:, None]).any(1).sum()) / len(labels))
    assert len(calls) == 5
    calls.clear()
    assert train.evaluate(model, batches, "cpu") == reference
    assert len(calls) == 1
    model.train()
    model(batches[0][0]).sum().backward()
    assert len(calls) == 2
    assert model[0].parametrizations.weight.original.grad is not None
    hook.remove()




def test_training_loss_is_sample_weighted_across_a_partial_batch():
    model = nn.Linear(4, 10)
    batches = [(torch.randn(size, 4), torch.randint(10, (size,))) for size in (3, 3, 1)]
    cfg = Config(method="dense", lr=0., accum_steps=2)
    optimizer = train.optimizer_for(model, cfg)
    scheduler = train.scheduler_for(optimizer, cfg, 2)
    expected = nn.CrossEntropyLoss()(model(torch.cat([x for x, _ in batches])), torch.cat([y for _, y in batches]))
    actual = train.train_epoch(model, batches, optimizer, scheduler, nn.CrossEntropyLoss(), cfg, "cpu")
    assert actual == pytest.approx(float(expected.detach()), abs=1e-6)
