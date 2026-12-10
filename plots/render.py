"""Render the supplied CSV data using a plot-only JSON config."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from plots import style

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def group_rows(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def stats(rows, key):
    values = [float(row[key]) for row in rows]
    return mean(values), stdev(values) if len(values) > 1 else 0.


def trajectory(history, output, group="simplevit_cifar10_mp", title="SimpleViT, MP"):
    import matplotlib.pyplot as plt

    rows = [row for row in history if row["group"] == group]
    epochs = max(int(row["epoch"]) for row in rows)
    x = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(style.PANEL, 2.7), sharex=True)
    fig.subplots_adjust(left=.29, right=.94, bottom=.16, top=.90, hspace=.25)
    axes[0].plot(x, [float(row["mean_bits"]) for row in rows], color=style.ORANGE, label=r"$\bar b$")
    axes[0].plot(x, [float(row["mean_continuous_bits"]) for row in rows], color=".4",
                 linestyle="--", linewidth=.75, label=r"$\bar\beta$")
    axes[0].legend(loc="upper right")
    axes[0].set(ylabel=r"Mean $b$ (bits)", ylim=(1.8, 8.2), yticks=[2, 4, 6, 8], title=title)
    axes[1].plot(x, [float(row["sparsity"]) for row in rows], color=style.BLUE)
    axes[1].set(ylabel="Sparsity (%)", ylim=(0, 100), yticks=[0, 50, 100], xlabel="Epoch",
                xlim=(1, epochs), xticks=[1, epochs // 2, epochs])
    for ax in axes:
        style.axes(ax)
    style.save(fig, output, "simplevit_initialization_panel")


def stability(history, output, groups, window, x_ticks=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.95), sharex=True)
    fig.subplots_adjust(left=.14, right=.95, bottom=.25, top=.81, wspace=.68)
    for ax, metric, ylabel in ((axes[0], "top1", "Test accuracy (%)"),
                               (axes[1], "bit_switches", "Cumulative layerwise\nbit-width changes")):
        for index, (group, label) in enumerate(groups.items()):
            color = (style.ORANGE, style.BLUE)[index % 2]
            rows = [row for row in history if row["group"] == group]
            traces = []
            for seed_rows in group_rows(rows, "seed").values():
                seed_rows.sort(key=lambda row: int(row["epoch"]))
                x = np.array([int(row["epoch"]) for row in seed_rows])
                y = np.array([float(row[metric]) for row in seed_rows])
                if metric == "bit_switches":
                    y = y.cumsum()
                ax.plot(x, y, color=color, alpha=.27, linewidth=.6)
                traces.append(y)
            ax.plot(x, np.mean(traces, axis=0), color=color, label=label)
        ax.set(xlim=window, xlabel="Epoch", ylabel=ylabel)
        if x_ticks is not None:
            ax.set_xticks(x_ticks)
        if metric == "bit_switches":
            ax.set_ylim(bottom=0)
        style.axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .99), ncol=2, columnspacing=1)
    style.save(fig, output, "resnet20_adjacent_gradients")


def lambda_sensitivity(summaries, output, groups, title="ResNet-20, W4", x_ticks=None):
    import matplotlib.pyplot as plt

    x, accuracy, bops, acc_sd, bop_sd = [], [], [], [], []
    for group, strength in sorted(groups.items(), key=lambda item: item[1]):
        rows = [row for row in summaries if row["group"] == group]
        a, sa = stats(rows, "top1")
        b, sb = stats(rows, "bops")
        x.append(strength)
        accuracy.append(a); acc_sd.append(sa)
        bops.append(b); bop_sd.append(sb)
    fig, axes = plt.subplots(2, 1, figsize=(style.PANEL, 2.7), sharex=True)
    fig.subplots_adjust(left=.29, right=.94, bottom=.16, top=.90, hspace=.25)
    for ax, y, sd in ((axes[0], accuracy, acc_sd), (axes[1], bops, bop_sd)):
        ax.errorbar(x, y, yerr=sd, color=style.ORANGE, marker="s", markersize=3, capsize=2)
        style.axes(ax)
    axes[0].set(ylabel="Accuracy (%)", yticks=[88, 90], title=title)
    axes[1].set(ylabel="Rel. BOPs (%)", yticks=[5, 10], xlabel=r"$\lambda$")
    if x_ticks is not None:
        axes[1].set_xticks(x_ticks)
    style.save(fig, output, "resnet20_wide_lambda_panel")


def _layer_bars(ax, by_layer, metric, scale, color, direction=1):
    x = [int(index) for index, _ in by_layer]
    values = np.array([stats(layer, metric)[0] for _, layer in by_layer]) * scale
    ax.bar(x, direction * values, color=color, width=.72)
    return values


def allocation_pair(layers, output, group="simplevit_cifar10_mp", title="SimpleViT, MP"):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    rows = [row for row in layers if row["group"] == group]
    by_layer = sorted(group_rows(rows, "index").items(), key=lambda item: int(item[0]))
    count = len(by_layer)
    fig = plt.figure(figsize=(style.COLUMN, 2.05))
    grid = fig.add_gridspec(2, 2, left=.14, right=.97, bottom=.22, top=.82, hspace=0, wspace=.75)
    sparsity = fig.add_subplot(grid[0, 0])
    bits = fig.add_subplot(grid[1, 0], sharex=sparsity)
    cost = fig.add_subplot(grid[:, 1])
    _layer_bars(sparsity, by_layer, "sparsity", 100., style.BLUE)
    _layer_bars(bits, by_layer, "bits", 1., style.ORANGE)
    sparsity.set(ylim=(0, 105), yticks=[0, 50, 100], ylabel="Sparsity (%)", title="(a) Allocation")
    bits.set(ylim=(8.5, 0), yticks=[2, 4, 6, 8], ylabel=r"$b$ (bits)", xlabel="Layer")
    sparsity.spines["bottom"].set_visible(False)
    sparsity.tick_params(axis="x", bottom=False, labelbottom=False)
    bits.spines["top"].set_visible(True)
    dense = _layer_bars(cost, by_layer, "dense_bops", 1e-9, style.BLUE)
    compressed = _layer_bars(cost, by_layer, "compressed_bops", 1e-9, style.ORANGE, direction=-1)
    extent = 1.05 * max(max(dense), max(compressed))
    cost.set(ylim=(-extent, extent), ylabel="BOPs (G, symlog)", xlabel="Layer", title="(b) BOPs")
    cost.axhline(0, color=".4", linewidth=.4, zorder=0)
    cost.set_yscale("symlog", base=10, linthresh=.01)
    cost.set_yticks([-10, -1, -.1, -.01, 0, .01, .1, 1, 10])
    cost.yaxis.set_minor_locator(NullLocator())
    cost.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}"))
    for ax in (sparsity, bits, cost):
        ax.set(xlim=(.3, count + .7), xticks=[1, (count + 1) // 2, count])
        style.axes(ax)
    fig.suptitle(title, y=.99, fontsize=style.FONT)
    style.save(fig, output, "simplevit_mp_allocation_pair_symlog")


def quantizer_curve(weight, bits, threshold=None):
    """The paper's scalar forward operator at R=1; schematic, not run data."""
    levels = 2 ** (bits - 1) - 1
    if threshold is None:
        step = 1 / levels
        return np.clip(np.rint(weight / step), -levels, levels) * step
    step = (1 - threshold) / (levels - .5) + 1e-8
    shift = threshold - step / 2
    compressed = np.sign(weight) * np.maximum(np.abs(weight) - shift, 0)
    codes = np.clip(np.rint(compressed / step), -levels, levels)
    return step * codes + shift * np.sign(codes)


def quantizers(output, bits=3, threshold=.55):
    """Quantization levels over a common, illustrative normal weight density."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from statistics import NormalDist

    if type(bits) is not int or not 2 <= bits <= 16 or not 0 <= threshold <= 1:
        raise ValueError("Quantizer plot needs integer bits in [2, 16] and threshold in [0, 1]")
    levels = 2 ** (bits - 1) - 1
    uniform_zero = .5 / levels
    codes = np.arange(1, levels + 1)
    missing = codes[(codes + .5) / levels <= threshold] / levels
    unreachable = np.concatenate((-missing[::-1], missing))
    # Match the quantizer's R=1=P99(|W|) range convention for normal inputs.
    sigma = 1 / NormalDist().inv_cdf(.995)

    def density(values):
        return np.exp(-.5 * (values / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    weight = np.linspace(-1.08, 1.08, 1001)
    peak = density(0.)
    # Lower the density's displayed height by 20% without changing its values.
    height_reference = peak / .8
    panels = [("uniform", "(a) Uniform"), ("pruned", "(b) P+U"), ("codeq", "(c) CoDeQ")]
    fig, axes = plt.subplots(1, 3, figsize=(style.COLUMN, 1.75), sharey=True)
    fig.subplots_adjust(left=.14, right=.97, bottom=.34, top=.82, wspace=.24)
    for ax, (kind, title) in zip(axes, panels):
        zero = {"uniform": uniform_zero, "pruned": max(threshold, uniform_zero), "codeq": threshold}[kind]
        ax.fill_between(weight, density(weight), color=".85", linewidth=0, zorder=0)
        pruned_weight = np.linspace(-zero, zero, 501)
        ax.fill_between(pruned_weight, density(pruned_weight), color=style.RED,
                        alpha=.25, linewidth=0, zorder=1)
        ax.plot(weight, density(weight), color=".45", linewidth=.85, zorder=2)
        if kind == "codeq":
            step = (1 - threshold) / (levels - .5) + 1e-8
            positive = threshold + (codes - .5) * step
        else:
            positive = codes / levels
            if kind == "pruned":
                positive = positive[(codes + .5) / levels > threshold]
        reachable = np.concatenate((-positive[::-1], [0.], positive))
        ax.vlines(reachable, 0, 1.06 * height_reference, color=style.BLUE, linewidth=.7, zorder=3)
        if kind == "pruned" and unreachable.size:
            ax.vlines(unreachable, 0, 1.06 * height_reference, color=".55", linestyle="--",
                      linewidth=.65, zorder=3)
        ax.set(xlim=(-1.08, 1.08), ylim=(0, 1.15 * height_reference), xticks=[-1, 0, 1],
               yticks=[], title=title)
        ax.title.set_fontsize(style.SMALL)
        style.axes(ax, xlabel=style.SMALL, ylabel=style.FONT)
    axes[0].set_ylabel("Density", labelpad=3)
    fig.supxlabel("Quantization level", y=.17, fontsize=style.SMALL)
    handles = [Patch(facecolor=".85", edgecolor=".45", label="Normal weights"),
               Patch(facecolor=style.RED, alpha=.25, edgecolor="none", label="Pruned weights"),
               Line2D([], [], color=style.BLUE, marker="|", linestyle="none",
                      markersize=7, label="Quantization levels")]
    if unreachable.size:
        handles.append(Line2D([], [], color=".55", linestyle="--", label="Unreachable levels"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 0),
               ncol=2, fontsize=style.TICK, columnspacing=1.4, handlelength=1.8)
    style.save(fig, output, "quantizer_comparison")


def schematic(output):
    """Update the old paper's simple schematic for the current method."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path as MplPath

    width, height = style.COLUMN, 3.5
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    forward, backward = ".60", style.RED
    parameter, inputs = "#743b7c", "#508451"

    def box(x, y, w, h, color, lines, fontsize=style.FONT):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=.055", linewidth=1.05,
            edgecolor=color, facecolor=to_rgba(color, .07), zorder=2))
        ax.text(x, y, "\n".join(lines), ha="center", va="center",
                fontsize=fontsize, linespacing=1.55, color=".12", zorder=3)

    def arrow(points, color=forward):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=7, linewidth=1,
            color=color, zorder=1))

    left, right = .98, 2.50
    box(left, 3.10, 1.30, .46, parameter, [r"$\mathbf{w}$", "Model weights"])
    box(left, 2.23, 1.40, .52, style.BLUE,
        [r"$\tilde q(\mathbf{w};s,d(\theta_{\mathrm{dz}}),b(\theta_{\mathrm{bit}}))$",
         "Dead-zone quantizer"], fontsize=7.5)
    box(right, 2.23, 1.14, .70, parameter,
        ["Learned parameters", r"$\theta_{\mathrm{dz}}$: pruning",
         r"$\theta_{\mathrm{bit}}$: precision"], fontsize=7)
    box(left, 1.36, 1.40, .46, style.BLUE, ["MatMul / Conv"])
    box(right, 1.36, 1.14, .46, inputs, [r"$x$", "Input activations"], fontsize=7.5)
    box(left, .49, 1.75, .50, style.BLUE,
        [r"$\mathcal{L}=\mathcal{L}_{\mathrm{task}}(\hat W)"
         r"+\lambda\mathcal{R}$"], fontsize=8)

    # Preserve the original paired forward/backward arrows and side inputs.
    for top, bottom in ((2.87, 2.49), (1.97, 1.59), (1.13, .74)):
        arrow([(left - .05, top), (left - .05, bottom)])
        arrow([(left + .05, bottom), (left + .05, top)], backward)
    ax.text(left - .16, 1.78, r"$\hat{\mathbf{w}}$", ha="right", va="center",
            fontsize=style.FONT, color=".12")
    arrow([(1.93, 2.30), (1.68, 2.30)])
    arrow([(1.68, 2.16), (1.93, 2.16)], backward)
    arrow([(1.93, 1.36), (1.68, 1.36)])
    # The new joint penalty directly trains the compression parameters.
    arrow([(1.855, .49), (3.18, .49), (3.18, 2.23), (3.07, 2.23)], backward)

    fig.legend(handles=[Line2D([], [], color=color, label=text, linewidth=1)
                        for text, color in (("Forward", forward), ("Backward", backward))],
               loc="lower center", bbox_to_anchor=(.5, .005), ncol=2,
               fontsize=style.TICK, handlelength=2, columnspacing=2)
    style.save(fig, output, "codeq_method_overview")


def kernel(measurements, output, shapes, methods, sparsities, focus_sparsities, rows=8, title=""):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter

    colors = {"fp16": ".25", "marlin": style.BLUE, "flash": style.ORANGE,
              "spinfer": style.RED, "cusparse": ".6"}
    records = {}
    for row in measurements:
        shape = [int(row["N"]), int(row["K"])]
        target = float(row["target_sparsity"])
        if (int(row["T"]) != rows or shape not in shapes.values()
                or row["method"] not in methods or target not in sparsities):
            continue
        key = (*shape, target, row["method"])
        if row["status"] != "passed" or key in records:
            raise ValueError("Kernel plots require one validated measurement per method/case")
        record = {name: float(row[name]) for name in ("median_us", "p10_us", "p90_us")}
        record.update({name: int(row[name]) for name in
                       ("stored_weight_bytes", "workspace_bytes", "input_output_bytes", "total_bytes")})
        if record["total_bytes"] != sum(record[name] for name in
                ("stored_weight_bytes", "workspace_bytes", "input_output_bytes")):
            raise ValueError("Kernel total execution memory must include weights, workspace and input/output")
        records[key] = record
    expected = {(n, k, s, method) for n, k in shapes.values() for s in sparsities for method in methods}
    if records.keys() != expected or "fp16" not in methods or not set(focus_sparsities) <= set(sparsities):
        raise ValueError("Incomplete kernel plot data or invalid focus sparsities")

    def measured(shape, sparsity, method):
        return records[(*shape, sparsity, method)]

    def legend(fig, handles, title_y=.875, ncol=3):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1),
                   ncol=ncol, columnspacing=1.2, handlelength=1.6)
        if title_y is not None:
            fig.suptitle(title, y=title_y, fontsize=style.SMALL)

    # Main paper: configured operating points, with the same shapes and comparators.
    single = len(focus_sparsities) == 1
    fig, axes = plt.subplots(2*len(focus_sparsities), 1,
                            figsize=(style.COLUMN, 3.8 if single else 6.6), squeeze=False)
    fig.subplots_adjust(left=.19, right=.97, bottom=.10 if single else .06,
                        top=.78 if single else .90, hspace=.72)
    competitors = [method for method in methods if method != "fp16"]
    x, width = np.arange(len(shapes)), .18
    for index, sparsity in enumerate(focus_sparsities):
        for column, metric in enumerate(("median_us", "total_bytes")):
            ax = axes[2*index+column, 0]
            highlights = []
            for m, method in enumerate(competitors):
                values = [measured(shape, sparsity, "fp16")[metric] / measured(shape, sparsity, method)[metric]
                          for shape in shapes.values()]
                positions = x + (m-(len(competitors)-1)/2)*width
                ax.bar(positions, np.array(values)-(1 if column else 0), width,
                       bottom=1 if column else 0, color=colors[method], edgecolor="white", linewidth=.35, zorder=3)
                highlights.extend(zip(values, positions))
            ax.axhline(1, color=colors["fp16"], linestyle="--", linewidth=.8, zorder=4)
            ax.set_xticks(x, list(shapes))
            ax.set_xlim(-.6, len(shapes)-.4)
            ax.grid(axis="y", alpha=.25, linewidth=.4, zorder=0)
            letter = chr(ord("a")+2*index+column)
            ax.set_title(f"({letter}) {100*sparsity:g}% sparsity: " + ("memory" if column else "latency"))
            ax.set_ylabel("Execution memory\nreduction" if column else "Speedup over\ncuBLASLt")
            if column:
                ax.set_yscale("log", base=2)
                upper = 2**np.ceil(np.log2(max(highlights)[0]))*1.25 if single else 80
                ax.set_ylim(.85, upper)
                ax.yaxis.set_major_locator(FixedLocator([v for v in (1, 2, 4, 8, 16, 32, 64) if v < upper]))
                ax.minorticks_off()
            else:
                upper = np.ceil(max(highlights)[0])+.2 if single else 3.85
                ax.set_ylim(0, upper)
                ax.yaxis.set_major_locator(FixedLocator(range(int(upper)+1)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
            value, position = max(highlights)
            ax.annotate(f"{value:.2f}×", (position, value), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=style.TICK)
            style.axes(ax)
    handles = [Line2D([], [], color=colors["fp16"], linestyle="--", label=methods["fp16"])]
    handles += [Patch(facecolor=colors[method], label=methods[method]) for method in competitors]
    legend(fig, handles, title_y=None, ncol=2)
    style.save(fig, output, "kernel_t8_focus")

    # Appendix: every measured sparsity, with absolute latency and total execution memory.
    fig, axes = plt.subplots(2, len(shapes), figsize=(2*style.COLUMN, 3.9), sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=.09, right=.99, bottom=.14, top=.73, hspace=.28, wspace=.14)
    for column, (name, shape) in enumerate(shapes.items()):
        for method in methods:
            curve = [measured(shape, sparsity, method) for sparsity in sparsities]
            options = dict(color=colors[method], linestyle="--" if method == "fp16" else "-",
                           marker="o", markersize=2.2)
            axes[0, column].errorbar(range(len(sparsities)), [r["median_us"] for r in curve],
                yerr=[[max(0, r["median_us"]-r["p10_us"]) for r in curve],
                      [max(0, r["p90_us"]-r["median_us"]) for r in curve]],
                capsize=1, elinewidth=.5, **options)
            axes[1, column].plot(range(len(sparsities)), [r["total_bytes"]/2**20 for r in curve], **options)
        axes[0, column].set_title(f"{name}\n({shape[0]:,} × {shape[1]:,})", fontsize=style.SMALL)
        for ax, ticks in ((axes[0, column], [10, 20, 40, 80, 160, 320, 640, 1280]),
                          (axes[1, column], [.25, 1, 4, 16, 64, 256, 1024])):
            ax.set_yscale("log", base=2)
            ax.set_xticks(range(len(sparsities)), [f"{100*s:g}" for s in sparsities])
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.minorticks_off()
            ax.grid(axis="y", alpha=.25, linewidth=.4)
            style.axes(ax)
    axes[0, 0].set_ylabel("Latency (µs)")
    axes[1, 0].set_ylabel("Total execution memory (MiB)")
    fig.supxlabel("Target weight sparsity (%)", y=.025, fontsize=style.FONT)
    legend(fig, [Line2D([], [], color=colors[method], linestyle="--" if method == "fp16" else "-",
                        marker="o", markersize=2.2, label=label) for method, label in methods.items()])
    style.save(fig, output, "kernel_t8_latency_memory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "plots/data")
    parser.add_argument("--config", type=Path, default=ROOT / "plots/config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "plots/figures")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    names = {"trajectory", "stability", "lambda_sensitivity", "allocation", "quantizers", "schematic", "kernel"}
    if not isinstance(config, dict) or not config or config.keys() - names:
        parser.error(f"Plot config must contain one or more of {sorted(names)}")
    style.setup()
    args.output.mkdir(parents=True, exist_ok=True)
    if "trajectory" in config:
        trajectory(read_csv(args.data / "history.csv"), args.output, **config["trajectory"])
    if "stability" in config:
        stability(read_csv(args.data / "history.csv"), args.output, **config["stability"])
    if "lambda_sensitivity" in config:
        lambda_sensitivity(read_csv(args.data / "summary.csv"), args.output, **config["lambda_sensitivity"])
    if "allocation" in config:
        allocation_pair(read_csv(args.data / "layers.csv"), args.output, **config["allocation"])
    if "quantizers" in config:
        quantizers(args.output, **config["quantizers"])
    if "schematic" in config:
        schematic(args.output, **config["schematic"])
    if "kernel" in config:
        kernel(read_csv(args.data / "kernel_t8_measurements.csv"), args.output, **config["kernel"])
    print(f"Rendered figures to {args.output}")


if __name__ == "__main__":
    main()
