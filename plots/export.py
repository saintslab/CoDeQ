"""Export only the measurements needed by the paper figures, from native runs."""
import argparse
import csv
import json
import math
from pathlib import Path

from codeq.config import Config, config_key, load_config, load_recipe, recipe_name, validate
from codeq.utils.experiments import completed_runs

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No measurements for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bit_switches(previous, current):
    """Count changed layers at consecutive epoch snapshots, not optimizer steps."""
    if previous is None:
        return None
    if current["epoch"] != previous["epoch"] + 1 or current["layers"].keys() != previous["layers"].keys():
        raise ValueError("Bit switches require consecutive epochs with identical layer names")
    return sum(layer["weight_bits"] != previous["layers"][name]["weight_bits"]
               for name, layer in current["layers"].items())


def recipe_runs(config_path, runs):
    """Find the latest completed attempt of every seed in the requested config."""
    cfg, seeds = load_recipe(ROOT / config_path)
    validate(cfg)
    available = runs.get(config_key(cfg), {})
    missing = set(seeds) - available.keys()
    if missing:
        raise ValueError(f"Missing completed seeds {sorted(missing)} for {config_path}")
    return cfg, [(seed, available[seed]) for seed in seeds]


def geometry(config_path):
    """Use the shared tracker's actual Conv/Linear MAC geometry on a synthetic input."""
    import torch
    from torch_weighttracker.calculations import CalcType
    from torch_weighttracker.trackers.unstructured_bops import UnstructuredBOPs
    from codeq import models
    from codeq.utils import metrics

    cfg = load_config(config_path)
    if cfg.pretrained or cfg.dataset != "cifar10":
        raise ValueError("The allocation figures require scratch CIFAR-10 models")
    model = models.build(cfg).eval()
    tracker = metrics.tracker(model, torch.zeros(1, 3, 32, 32))
    context = UnstructuredBOPs.calculation_context(tracker, ignore=metrics.NORMS)
    calculations = tracker.ensure_calculations((CalcType.BASELINE_MACS_PR_MODULE,), context=context)
    macs = calculations[CalcType.BASELINE_MACS_PR_MODULE]().tolist()
    return {name: {"macs": count, "weights": module.weight.numel()}
            for name, module, count in zip(context.weighted_module_names, context.weighted_modules, macs)}


def layer_rows(row, coefficients):
    if row["layers"].keys() != coefficients.keys():
        raise ValueError("Recorded layers do not match the shared model geometry")
    baseline = sum(layer["macs"] for layer in coefficients.values()) * 32 * 32
    records = []
    for index, (name, layer) in enumerate(row["layers"].items(), 1):
        if not 0 <= layer["sparsity"] <= 1:
            raise ValueError("Layer sparsity must be a fraction")
        macs = coefficients[name]["macs"]
        records.append({
            "index": index, "layer": name, "weights": coefficients[name]["weights"],
            "bits": layer["weight_bits"], "sparsity": layer["sparsity"], "macs": macs,
            "dense_bops": macs * 32 * 32,
            "compressed_bops": macs * layer["act_bits"] * layer["weight_bits"] * (1 - layer["sparsity"]),
        })
    measured = 100 * sum(layer["compressed_bops"] for layer in records) / baseline
    if not math.isclose(measured, row["bops"], rel_tol=2e-5, abs_tol=1e-5):
        raise ValueError(f"Reconstructed layer BOPs {measured} disagree with recorded BOPs {row['bops']}")
    return records


def clipped_survivor_mse(diagnostic, variant):
    """MSE against clip(w, -R, R) on actual nonzero outputs.

    The saved in-range SSE is unchanged. Every surviving outlier reconstructs
    to the saturation endpoint, so its clipped error follows from the stored
    radius/cutoff. This retains the training operator's float32 endpoint error.
    """
    import torch
    from codeq.quantization import make_weight_quantizer

    squared_error, count = 0., 0
    with torch.no_grad():
        for layer in diagnostic["layers"].values():
            radius = torch.tensor(layer["radius"], dtype=torch.float32)
            cutoff = torch.tensor(layer["threshold_fraction"], dtype=torch.float32)
            probe = torch.maximum(2 * radius, torch.ones_like(radius))
            cfg = Config(quantizer_variant=variant, w_bits=layer["weight_bits"])
            quantizer = make_weight_quantizer(cfg, radius)
            if variant == "magnitude_uniform_sigmoid":
                endpoint = quantizer(probe, radius=radius, threshold=radius * cutoff)
            else:
                endpoint = quantizer._on_grid(probe, radius, 2 * radius * cutoff, quantizer.bits())
            nnz = layer["nonzero_weight_error"]["count"]
            inside = layer["nonzero_in_range_error"]
            squared_error += inside["squared_error"] + (nnz - inside["count"]) * (float(endpoint) - float(radius)) ** 2
            count += nnz
    return squared_error / count if count else None


def export_runs(sources, run_roots, output):
    runs = {config_key(group[0][0]): {cfg.seed: history for cfg, _, _, history in group}
            for group in completed_runs(run_roots)}
    histories, summaries, allocations, diagnostics = [], [], [], []
    for group, spec in sources.get("groups", {}).items():
        config, records = recipe_runs(spec["config"], runs)
        if not set(spec.get("history_seeds", [])) <= {seed for seed, _ in records}:
            raise ValueError(f"History seeds do not belong to the recipe for {group}")
        coefficients = geometry(ROOT / spec["config"]) if spec.get("layers") else None
        for seed, history in records:
            prefix = {"group": group, "seed": seed}
            summaries.append({**prefix, **{key: history[-1][key] for key in
                                          ("epoch", "top1", "bops", "sparsity", "mean_bits")}})
            if seed in spec.get("history_seeds", []):
                start, stop = spec.get("history_window", [1, config.epochs])
                if not 1 <= start <= stop <= config.epochs:
                    raise ValueError(f"Invalid history window for {group}")
                previous = None
                for row in history:
                    switches = bit_switches(previous, row)
                    if start <= row["epoch"] <= stop:
                        histories.append({**prefix, **{key: row[key] for key in
                            ("epoch", "top1", "sparsity", "mean_bits")},
                            "mean_continuous_bits": row.get("mean_continuous_bits"),
                            "bit_switches": switches})
                    previous = row
            if coefficients is not None:
                allocations.extend({**prefix, **layer} for layer in layer_rows(history[-1], coefficients))
    for config_path in sources.get("diagnostics", {}).get("configs", []):
        config, records = recipe_runs(config_path, runs)
        for seed, history in records:
            row = history[-1]
            diagnostic = row.get("weight_diagnostics")
            if diagnostic is None:
                raise ValueError(f"Final weight diagnostics missing for {config_path}, seed {seed}; enable quantization_diagnostics")
            diagnostics.append({
                "config": recipe_name(config_path), "seed": seed,
                "method": "CoDeQ" if config.quantizer_variant == "deadzone_clamped" else "Prune + uniform",
                "lambda": config.bop_cost_lambda, "top1": row["top1"], "bops": row["bops"],
                "clipped_nnz_mse": clipped_survivor_mse(diagnostic, config.quantizer_variant),
                "reachable_levels": diagnostic["mean_reachable_nonzero_levels"],
            })
    outputs = {"history": histories, "summary": summaries, "layers": allocations, "prune_uniform_w4": diagnostics}
    if not any(outputs.values()):
        raise ValueError("No figure recipes configured")
    for name, rows in outputs.items():
        if rows:
            write_csv(output / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", type=Path, required=True,
                        help="Native run tree; repeat to combine local collections")
    parser.add_argument("--sources", type=Path, default=ROOT / "plots/sources.json")
    parser.add_argument("--output", type=Path, default=ROOT / "plots/data")
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text())
    export_runs(sources, args.run_root, args.output)
    print(f"Exported paper measurements to {args.output}")


if __name__ == "__main__":
    main()
