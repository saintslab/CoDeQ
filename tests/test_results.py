"""Native final-epoch result validation, grouping and CSV exports."""
import csv
import json
import sys
from dataclasses import asdict, replace

import pytest

import sweep
from codeq.config import Config, load_config
from codeq.utils.experiments import completed_runs, read_run, save_json


def test_completed_runs_keeps_each_config_and_latest_attempt_per_seed(tmp_path, write_run):
    cfg = Config(epochs=2)
    write_run(tmp_path / "old", cfg, top1=99., completed_at=100.)
    write_run(tmp_path / "latest", cfg, top1=80., completed_at=200.)
    write_run(tmp_path / "seed_43", replace(cfg, seed=43), top1=81.)
    write_run(tmp_path / "unfinished", cfg, top1=100., complete=False)
    write_run(tmp_path / "other_config", replace(cfg, lr=.01), top1=98.)
    groups = completed_runs([tmp_path])
    assert len(groups) == 2
    repeated, = [group for group in groups if group[0][0].lr == cfg.lr]
    assert [item[0].seed for item in repeated] == [42, 43]
    assert [item[2]["top1"] for item in repeated] == [80., 81.]
    assert repeated[0][1].parent.name == "latest"
    other, = [group for group in groups if group[0][0].lr != cfg.lr]
    assert other[0][2]["top1"] == 98.


def test_completed_runs_does_not_require_runtime_metadata(tmp_path, write_run):
    for seed, info in [(42, None), (43, {"python": "different", "packages": {"torch": "different"}})]:
        write_run(tmp_path / str(seed), Config(epochs=2, seed=seed), info=info)
    (tmp_path / "43/metadata.json").write_text("not JSON")
    group, = completed_runs([tmp_path])
    assert [item[0].seed for item in group] == [42, 43]
    assert all(item[2]["top1"] == 90. for item in group)


def test_completed_run_rejects_nonfinal_scores(tmp_path, write_run):
    write_run(tmp_path, Config(), top1=99., bops=1.)
    summary = json.loads((tmp_path / "summary.json").read_text())
    save_json(tmp_path / "summary.json", summary | {"epoch": 1})
    with pytest.raises(ValueError, match="nonfinal"):
        read_run(tmp_path)


@pytest.mark.parametrize("field", ["top1", "bops", "layers"])
def test_completed_run_rejects_summary_history_conflicts(tmp_path, write_run, field):
    directory = write_run(tmp_path / "run")
    summary = json.loads((directory / "summary.json").read_text())
    summary[field] = {"incorrect": {}} if field == "layers" else summary[field] + 1
    save_json(directory / "summary.json", summary)
    with pytest.raises(ValueError, match="Summary/history mismatch"):
        read_run(directory)


@pytest.mark.parametrize("damage", ["missing", "truncated", "unordered", "nonfinite"])
def test_completed_run_evidence_must_be_complete_and_finite(tmp_path, write_run, damage):
    directory = write_run(tmp_path / "run")
    path = directory / "history.jsonl"
    history = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == "missing":
        path.unlink()
    else:
        if damage == "truncated":
            history.pop()
        elif damage == "unordered":
            history.reverse()
        else:
            history[0]["top1"] = float("nan")
        path.write_text("".join(json.dumps(row) + "\n" for row in history))
    with pytest.raises(ValueError):
        read_run(directory)


def test_runtime_info_does_not_need_git_or_a_source_checkout(tmp_path, monkeypatch):
    from codeq.utils.experiments import metadata

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    info = metadata()
    assert {"pillow", "fvcore", "einops", "wandb"} <= info["packages"].keys()
    assert info["python"] and all(info["packages"].values())


def test_fresh_configs_run_and_export_without_selection_records(tiny_run, tmp_path, monkeypatch):
    """Install/run-config outputs suffice for paper CSV exports."""
    from plots.export import clipped_survivor_mse, main as export_main

    recipes, native = [], []
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for variant in ("deadzone_clamped", "magnitude_uniform_sigmoid"):
        cfg = replace(tiny_run, epochs=1, learn_bits=False, quantizer_variant=variant,
                      quantization_diagnostics=True, bop_cost_lambda=1., bop_cost_density="retained_span")
        values = asdict(cfg)
        values.pop("seed")
        recipe = inputs / f"{variant}.json"
        save_json(recipe, values | {"seeds": [42, 43]})
        runs = tmp_path / variant
        monkeypatch.setattr(sys, "argv", ["sweep.py", "run", "--config", str(recipe), "--out_dir", str(runs)])
        sweep.main()
        # Collected runs can move or be renamed, and metadata is informational.
        for summary in sorted(runs.rglob("summary.json")):
            directory = summary.parent
            seed = load_config(directory / "config.json").seed
            (directory / "metadata.json").unlink()
            directory.rename(directory.with_name(f"copied_seed_{seed}"))
        records = [read_run(path.parent) for path in runs.rglob("summary.json")]
        assert {record[0].seed for record in records} == {42, 43}
        assert all("weight_diagnostics" in record[2][-1] for record in records)
        native.extend(records)
        recipes.append(str(recipe))
    assert not list(inputs.glob("*.selection.json"))
    choices = {
        "groups": {"fresh": {"config": recipes[0], "history_seeds": [42]}},
        "diagnostics": {"configs": recipes},
    }
    for mode in ("groups", "diagnostics", "both"):
        sources = tmp_path / f"sources_{mode}.json"
        save_json(sources, choices if mode == "both" else {mode: choices[mode]})
        output = tmp_path / f"export_{mode}"
        monkeypatch.setattr(sys, "argv", ["plots.export", "--run-root", str(tmp_path), "--sources", str(sources), "--output", str(output)])
        export_main()
        expected = ({"history.csv", "summary.csv"} if mode in ("groups", "both") else set())
        expected |= {"prune_uniform_w4.csv"} if mode in ("diagnostics", "both") else set()
        assert {path.name for path in output.iterdir()} == expected
    with (tmp_path / "export_both/prune_uniform_w4.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and {row["method"] for row in rows} == {"CoDeQ", "Prune + uniform"}
    for row in rows:
        variant = "deadzone_clamped" if row["method"] == "CoDeQ" else "magnitude_uniform_sigmoid"
        record, = [record for record in native if record[0].seed == int(row["seed"]) and record[0].quantizer_variant == variant]
        result = record[2][-1]
        assert float(row["top1"]) == result["top1"]
        assert float(row["bops"]) == result["bops"]
        assert float(row["clipped_nnz_mse"]) == pytest.approx(clipped_survivor_mse(result["weight_diagnostics"], variant))
