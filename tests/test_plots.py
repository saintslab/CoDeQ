import csv
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from codeq.quantization import make_weight_quantizer, attach, weight_quantizer
from codeq.quantizers import uniform_quantize
from codeq.config import Config, RUNTIME_FIELDS, load_config, load_recipe, validate
from codeq.utils.experiments import save_json
from codeq.utils.diagnostics import weight_diagnostics
from plots.export import bit_switches, clipped_survivor_mse, export_runs, layer_rows

ROOT = Path(__file__).resolve().parents[1]


def test_switches_count_layers_and_include_the_window_boundary():
    before = {"epoch": 300, "layers": {"a": {"weight_bits": 2}, "b": {"weight_bits": 4}}}
    after = {"epoch": 301, "layers": {"a": {"weight_bits": 4}, "b": {"weight_bits": 4}}}
    assert bit_switches(None, before) is None
    assert bit_switches(before, after) == 1  # One layer changed by two bits.
    with pytest.raises(ValueError, match="consecutive"):
        bit_switches(before, {**after, "epoch": 302})
    with pytest.raises(ValueError, match="layer names"):
        bit_switches(before, {**after, "layers": {"c": {"weight_bits": 4}}})


def test_layer_costs_use_activation_bits_sparsity_and_mac_reuse():
    coefficients = {"a": {"macs": 100, "weights": 10}, "b": {"macs": 40, "weights": 40}}
    row = {"bops": 100 * (100 * 8 * 4 * .5 + 40 * 32 * 2 * .75) / (140 * 1024),
           "layers": {"a": {"weight_bits": 4, "act_bits": 8, "sparsity": .5},
                      "b": {"weight_bits": 2, "act_bits": 32, "sparsity": .25}}}
    layers = layer_rows(row, coefficients)
    assert [l["compressed_bops"] for l in layers] == [1600, 1920]
    assert sum(l["dense_bops"] for l in layers) == 140 * 1024
    with pytest.raises(ValueError, match="disagree"):
        layer_rows({**row, "bops": row["bops"] * 2}, coefficients)


@pytest.mark.parametrize("variant", ["deadzone_clamped", "magnitude_uniform_sigmoid"])
@pytest.mark.parametrize("radius", [0., 1.])
def test_clipped_survivor_mse_matches_direct_error_including_outliers_and_empty_layers(variant, radius):
    model = torch.nn.Sequential(torch.nn.Linear(11, 1, bias=False), torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-3., -1.3, -1., -.8, -.1, 0., .1, .8, 1., 1.3, 3.]]))
        model[1].weight.zero_()
    attach(model, Config(quantizer_variant=variant, w_bits=4))
    for layer in model:
        q = weight_quantizer(layer)
        q.statistic = lambda w: w.new_tensor(radius)
        with torch.no_grad():
            q.theta_dz.fill_(.6)
    diagnostic = weight_diagnostics(model)
    squared_error, count = 0., 0
    for layer in model:
        w, reconstructed = layer.parametrizations.weight.original.detach(), layer.weight.detach()
        mask = reconstructed != 0
        squared_error += float((reconstructed[mask].double() - w[mask].double().clamp(-radius, radius)).square().sum())
        count += int(mask.sum())
    assert clipped_survivor_mse(diagnostic, variant) == pytest.approx(squared_error / count, abs=1e-15)


def test_schematic_curves_match_the_production_quantizers():
    np = pytest.importorskip("numpy")
    pytest.importorskip("matplotlib")
    from plots.render import quantizer_curve

    w = torch.linspace(-1.08, 1.08, 5001, dtype=torch.float64)
    q = make_weight_quantizer(Config(quantizer_variant="deadzone_clamped", w_bits=3), w)
    with torch.no_grad():
        expected = q._on_grid(w, w.new_tensor(1.), w.new_tensor(1.2), q.bits())
        uniform = uniform_quantize(w, 3, w.new_tensor(1.))
    np.testing.assert_allclose(quantizer_curve(w.numpy(), 3, .6), expected.numpy(), atol=1e-12)
    np.testing.assert_allclose(quantizer_curve(w.numpy(), 3), uniform.numpy(), atol=1e-12)


@pytest.mark.parametrize("bits,threshold,missing,zero", [
    (2, .1, [], .5),
    (3, .9, [-2/3, -1/3, 1/3, 2/3], .9),
    (4, .4, [-2/7, -1/7, 1/7, 2/7], .4),
])
def test_quantizer_annotations_follow_custom_settings(tmp_path, monkeypatch, bits, threshold, missing, zero):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection, PolyCollection
    from plots import render, style

    style.setup()
    captured = []
    monkeypatch.setattr(style, "save", lambda fig, *args: captured.append(fig))
    render.quantizers(tmp_path, bits=bits, threshold=threshold)
    fig, = captured
    try:
        pruned = fig.axes[1]
        drawn = [segment[0, 0] for collection in pruned.collections
                 if isinstance(collection, LineCollection) and collection.get_linestyle()[0][1] is not None
                 for segment in collection.get_segments()]
        np.testing.assert_allclose(drawn, missing)
        fills = [collection for collection in pruned.collections if isinstance(collection, PolyCollection)]
        vertices = fills[1].get_paths()[0].vertices[:, 0]
        shaded = [vertices.min(), vertices.max()]
        np.testing.assert_allclose(shaded, [-zero, zero])
        normal = fig.axes[0].lines[0]
        for ax in fig.axes[1:]:
            np.testing.assert_allclose(ax.lines[0].get_xdata(), normal.get_xdata())
            np.testing.assert_allclose(ax.lines[0].get_ydata(), normal.get_ydata())
        labels = {text.get_text() for text in fig.legends[0].get_texts()}
        assert labels == {"Normal weights", "Pruned weights", "Quantization levels"} | (
            {"Unreachable levels"} if missing else set())
    finally:
        plt.close(fig)


@pytest.mark.parametrize("mismatch", ["seed", "settings", "incomplete"])
def test_export_requires_all_recipe_seeds_with_matching_settings(tmp_path, write_run, mismatch):
    cfg = Config(epochs=2)
    values = asdict(cfg)
    values.pop("seed")
    recipe = tmp_path / "recipe.json"
    save_json(recipe, values | {"seeds": [42, 43]})
    runs, output = tmp_path / "runs", tmp_path / "export"
    write_run(runs / "first", cfg)
    other = replace(cfg, seed=44 if mismatch == "seed" else 43,
                    lr=.5 if mismatch == "settings" else cfg.lr)
    write_run(runs / "second", other, complete=mismatch != "incomplete")
    with pytest.raises(ValueError, match=r"Missing completed seeds \[43\]"):
        export_runs({"groups": {"fresh": {"config": str(recipe)}}}, [runs], output)
    assert not output.exists()


def test_export_keeps_latest_seed_attempt_across_overlapping_collections(tmp_path, write_run):
    cfg = Config(epochs=2)
    recipe = tmp_path / "recipe.json"
    save_json(recipe, asdict(cfg))
    first, second = tmp_path / "first", tmp_path / "second"
    old = write_run(first / "renamed_z", cfg, top1=50., completed_at=100.)
    write_run(second / "renamed_a", replace(cfg, device="cpu", data_dir="other"), top1=60., completed_at=200.)
    # A fresh filesystem timestamp must not make a copied old attempt win.
    shutil.copytree(old, second / "copied_old", copy_function=shutil.copy)
    # The unfinished newest attempt must not replace the completed one.
    write_run(second / "20260103", cfg, top1=100., complete=False)
    output = tmp_path / "export"
    export_runs({"groups": {"fresh": {"config": str(recipe)}}}, [tmp_path, first, second], output)
    with (output / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and float(rows[0]["top1"]) == 60.


def test_committed_measurements_match_their_recipes_and_seeds():
    sources = json.loads((ROOT / "plots/sources.json").read_text())
    seeds = {name: load_recipe(ROOT / spec["config"])[1] for name, spec in sources["groups"].items()}
    with (ROOT / "plots/data/summary.csv").open() as f:
        summaries = {(r["group"], int(r["seed"])): r for r in csv.DictReader(f)}
    assert set(summaries) == {(name, seed) for name, recorded in seeds.items() for seed in recorded}
    for name, group in sources["groups"].items():
        path = ROOT / group["config"]
        validate(load_config(path))
    with (ROOT / "plots/data/layers.csv").open() as f:
        allocations = list(csv.DictReader(f))
    assert {row["group"] for row in allocations} == {"simplevit_cifar10_mp"}
    with (ROOT / "plots/data/history.csv").open() as f:
        histories = list(csv.DictReader(f))
    expected_epochs = set()
    for name, group in sources["groups"].items():
        cfg = load_config(ROOT / group["config"])
        start, stop = group.get("history_window", [1, cfg.epochs])
        expected_epochs.update((name, seed, epoch) for seed in group.get("history_seeds", [])
                               for epoch in range(start, stop + 1))
    assert {(r["group"], int(r["seed"]), int(r["epoch"])) for r in histories} == expected_epochs
    assert all(not row["bit_switches"] or int(row["bit_switches"]) >= 0 for row in histories)
    for name, group in sources["groups"].items():
        if not group.get("layers"):
            continue
        for seed in seeds[name]:
            rows = [r for r in allocations if r["group"] == name and int(r["seed"]) == seed]
            ratio = 100 * sum(float(r["compressed_bops"]) for r in rows) / sum(float(r["dense_bops"]) for r in rows)
            assert ratio == pytest.approx(float(summaries[name, seed]["bops"]), rel=2e-5)


def test_wide_w4_pressure_study_only_changes_lambda():
    sources = json.loads((ROOT / "plots/sources.json").read_text())
    groups = {name: group for name, group in sources["groups"].items() if name.startswith("resnet20_cifar10_w4_codeq_lambda")}
    plot_groups = json.loads((ROOT / "plots/config.json").read_text())["lambda_sensitivity"]["groups"]
    assert plot_groups.keys() == groups.keys()
    baseline, seeds = load_recipe(ROOT / next(iter(groups.values()))["config"])
    ignored = RUNTIME_FIELDS | {"seed", "bop_cost_lambda", "quantization_diagnostics", "track_compression_gradients"}
    settings = {key: value for key, value in asdict(baseline).items() if key not in ignored}
    strengths = set()
    for name, group in groups.items():
        config, recorded_seeds = load_recipe(ROOT / group["config"])
        strengths.add(config.bop_cost_lambda)
        assert plot_groups[name] == config.bop_cost_lambda
        assert {key: value for key, value in asdict(config).items() if key not in ignored} == settings
        assert set(recorded_seeds) == set(seeds)
    assert len(strengths) == len(groups)


def test_render_recreates_only_the_reported_assets_deterministically(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from PIL import Image
    from plots import render

    # The complete rendering bundle needs CSVs and the plot config only.
    bundle = tmp_path / "bundle"
    shutil.copytree(ROOT / "plots/data", bundle / "plots/data")
    shutil.copy2(ROOT / "plots/config.json", bundle / "plots/config.json")
    monkeypatch.setattr(render, "ROOT", bundle)
    sizes = {"quantizer_comparison": (780, 420), "codeq_method_overview": (780, 840),
             "resnet20_adjacent_gradients": (780, 468),
             "resnet20_wide_lambda_panel": (374, 648), "simplevit_initialization_panel": (374, 648),
             "simplevit_mp_allocation_pair_symlog": (780, 492),
             "kernel_t8_focus": (780, 912), "kernel_t8_latency_memory": (1560, 936)}
    expected = {f"{name}.{extension}" for name in sizes for extension in ("pdf", "png")}
    snapshots = []
    for attempt in range(2):
        output = tmp_path / str(attempt)
        monkeypatch.setattr(sys, "argv", ["plots.render", "--output", str(output)])
        render.main()
        assert {path.name for path in output.iterdir()} == expected
        for name, size in sizes.items():
            assert Image.open(output / f"{name}.png").size == size
        snapshots.append({path.name: path.read_bytes() for path in output.iterdir()})
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("sparsities", [[.95], [.95, .99]])
def test_kernel_focus_uses_requested_sparsities_and_reports_execution_memory(tmp_path, monkeypatch, sparsities):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from plots import render, style

    style.setup()
    figures = {}
    monkeypatch.setattr(style, "save", lambda fig, output, name: figures.update({name: fig}))
    options = json.loads((ROOT / "plots/config.json").read_text())["kernel"]
    options["focus_sparsities"] = sparsities
    rows = render.read_csv(ROOT / "plots/data/kernel_t8_measurements.csv")
    assert len(rows) == 120 and {int(row["T"]) for row in rows} == {8}
    render.kernel(rows, tmp_path, **options)
    try:
        focus = figures["kernel_t8_focus"]
        assert len(focus.axes) == 2*len(sparsities) and all(len(ax.patches) == 16 for ax in focus.axes)
        assert all("95%" in ax.get_title() for ax in focus.axes[:2])
        # Flash-LLM / Down: total execution footprint, rather than the ~77x weight-only ratio.
        assert focus.axes[1].patches[7].get_y()+focus.axes[1].patches[7].get_height() == pytest.approx(14.332309719446368)
        if .99 in sparsities:
            assert all("99%" in ax.get_title() for ax in focus.axes[2:])
            assert focus.axes[3].patches[7].get_y()+focus.axes[3].patches[7].get_height() == pytest.approx(50.24865986984519)
        assert focus.legends[0].get_texts()[0].get_text() == "cuBLASLt FP16"
        full = figures["kernel_t8_latency_memory"]
        assert len(full.axes) == 8
        assert all(len(ax.lines) == 5 and all(len(line.get_xdata()) == 6 for line in ax.lines)
                   for ax in full.axes[4:])
    finally:
        for fig in figures.values():
            plt.close(fig)


@pytest.mark.parametrize("plot", ["lambda_sensitivity", "stability"])
def test_custom_plot_uses_only_supplied_data_and_config(tmp_path, monkeypatch, plot):
    pytest.importorskip("matplotlib")
    from plots import render, style

    data, output = tmp_path / "data", tmp_path / "output"
    data.mkdir()
    if plot == "lambda_sensitivity":
        (data / "summary.csv").write_text("group,seed,top1,bops\nlow,42,85,2\nhigh,42,87,1\n")
        options = {"groups": {"low": 2, "high": 9}, "title": "Custom pressure"}
        expected = "resnet20_wide_lambda_panel"
    else:
        (data / "history.csv").write_text("group,seed,epoch,top1,bit_switches\nmine,42,1,85,1\nmine,42,2,87,2\n")
        options = {"groups": {"mine": "My gradient"}, "window": [1, 2]}
        expected = "resnet20_adjacent_gradients"
    config = tmp_path / "plot.json"
    save_json(config, {plot: options})
    monkeypatch.setattr(render, "ROOT", tmp_path / "no_training_repo")
    original, captured = style.save, []

    def capture(fig, destination, name):
        captured.append((fig.axes[0].lines[0].get_xdata().tolist(), fig.axes[0].get_title(),
                         fig.axes[0].get_legend_handles_labels()[1]))
        original(fig, destination, name)

    monkeypatch.setattr(style, "save", capture)
    monkeypatch.setattr(sys, "argv", ["plots.render", "--data", str(data), "--config", str(config), "--output", str(output)])
    render.main()
    assert {path.name for path in output.iterdir()} == {expected + ".pdf", expected + ".png"}
    if plot == "lambda_sensitivity":
        assert captured[0][:2] == ([2, 9], "Custom pressure")
    else:
        assert captured[0][0] == [1, 2] and captured[0][2] == ["My gradient"]


def test_allocation_uses_identical_symlog_units_and_means_without_error_bars(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.container import ErrorbarContainer
    from plots import render, style

    style.setup()
    captured = []
    monkeypatch.setattr(style, "save", lambda fig, output, name: captured.append(fig))
    rows = render.read_csv(ROOT / "plots/data/layers.csv")
    render.allocation_pair(rows, tmp_path)
    fig, = captured
    try:
        cost = fig.axes[2]
        assert cost.get_yscale() == "symlog"
        assert cost.get_ylim()[0] == -cost.get_ylim()[1]
        zero = cost.transData.transform((0, 0))[1]
        for value in (.001, .01, .1, 1, 10):
            assert cost.transData.transform((0, value))[1] - zero == pytest.approx(
                zero - cost.transData.transform((0, -value))[1])
        by_layer = sorted(render.group_rows(rows, "index").items(), key=lambda item: int(item[0]))
        count = len(by_layer)
        expected = [render.stats(layer, "compressed_bops")[0] / render.stats(layer, "dense_bops")[0]
                    for _, layer in by_layer]
        drawn = [-after.get_height() / before.get_height()
                 for before, after in zip(cost.patches[:count], cost.patches[count:])]
        np.testing.assert_allclose(drawn, expected)
        assert not any(isinstance(container, ErrorbarContainer) for ax in fig.axes for container in ax.containers)
        assert len(fig.texts) == 1  # Model title only; no ratio footer.
    finally:
        plt.close(fig)
