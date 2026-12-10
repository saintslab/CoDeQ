"""One current-quantizer matrix benchmark; CUDA execution is opt-in."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch
import codeq.quantization
import codeq.config
import codeq.quantizers

from codeq.utils.experiments import new_directory
from .fixtures import reconstruct, save, synthetic
from .native import FACTORIES, Native, candidates

ROOT = Path(__file__).resolve().parent


def load_suite(path):
    suite = json.loads(Path(path).read_text())
    required = {"matrices", "rows", "sparsities", "seeds", "methods", "rounds", "samples", "warmup", "settle_ms", "flush_mib", "quick"}
    if set(suite) != required:
        raise ValueError(f"Suite keys must be {sorted(required)}")
    for key in ("matrices", "rows", "sparsities", "seeds", "methods"):
        if not isinstance(suite[key], list) or not suite[key]:
            raise ValueError(f"Empty or invalid {key}")
    if any(not isinstance(x, list) or len(x) != 2
           or any(type(d) is not int or d < 1 or d > 65536 for d in x)
           or x[0]*x[1] >= 2147483616 for x in suite["matrices"]):
        raise ValueError("Invalid matrix shape")
    if any(t not in (8, 128) for t in suite["rows"]) or any(m not in FACTORIES for m in suite["methods"]):
        raise ValueError("Unknown method or unsupported input-row count")
    if any(not 0 <= s <= .99 for s in suite["sparsities"]):
        raise ValueError("Invalid sparsity")
    if any(type(s) is not int for s in suite["seeds"]):
        raise ValueError("Seeds must be integers")
    if any(type(suite[k]) is not int or suite[k] < 1 for k in ("rounds", "samples", "warmup", "flush_mib")):
        raise ValueError("Timing counts must be positive integers")
    if type(suite["settle_ms"]) is not int or suite["settle_ms"] < 0 or type(suite["quick"]) is not bool:
        raise ValueError("Invalid timing options")
    return suite


def quality(actual, expected):
    delta = actual.float() - expected.float()
    finite = bool(torch.isfinite(actual).all())
    if not finite:
        return {"finite": False, "relative_l2": None, "max_abs": None, "elementwise_pass": False, "passed": False}
    relative = float(delta.norm()/expected.float().norm().clamp_min(1e-12))
    result = {"finite": finite, "relative_l2": relative, "max_abs": float(delta.abs().max()),
              "elementwise_pass": bool((delta.abs() <= .01 + .02*expected.abs()).all())}
    result["passed"] = finite and relative <= .005 and result["elementwise_pass"]
    return result


def cpu_reference_check(x, weight, reference):
    """Independent FP64 dots at up to 128 coordinates, on both input seeds."""
    ids = torch.linspace(0, reference.numel()-1, min(128, reference.numel())).long()
    n = weight.shape[0]
    expected = (x.cpu()[ids//n].double() * weight[ids % n].double()).sum(-1).half().float()
    actual = reference.cpu().flatten()[ids].float()
    if not bool((torch.isfinite(actual) & ((actual-expected).abs() <= .003 + .005*expected.abs())).all()):
        raise RuntimeError("Dense reference failed independent CPU FP64 dots")


def measure(fn, output, eviction, samples, warmup, settle_ms, graph=True):
    start = torch.cuda.Event(enable_timing=True, external=graph)
    end = torch.cuda.Event(enable_timing=True, external=graph)
    def operation():
        if eviction is not None:
            eviction.zero_()
        output.fill_(float("nan"))
        start.record(); fn(); end.record()
    if graph:
        fn(); torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            operation()
        launch = captured.replay
    else:
        launch = operation
    deadline = time.monotonic() + settle_ms/1000
    while time.monotonic() < deadline:
        for _ in range(8):
            launch()
        end.synchronize()
    for _ in range(warmup):
        launch()
    end.synchronize()
    values = []
    for _ in range(samples):
        launch(); end.synchronize()
        values.append(start.elapsed_time(end)*1000)
    return values


def eligible(method, n, k):
    return not ((method == "marlin" and (n % 256 or k % 128))
                or (method == "flash" and (n % 256 or k % 64))
                or (method == "spinfer" and (n % 64 or k % 64)))


def unavailable(error):
    # Context-poisoning launch errors must stop the run, never become slow/absent candidates.
    message = str(error)
    return any(s in message for s in ("NOT_SUPPORTED", "cuBLASLt status 15"))


def write(path, value):
    temporary = Path(path).with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


@torch.inference_mode()
def benchmark_case(payload, rows, suite, dense_choices):
    weight = reconstruct(payload)
    n, k = weight.shape
    gpu_weight = weight.cuda()
    inputs = [torch.randn(rows, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float16).cuda()
              for seed in (29, 47)]
    references = [torch.nn.functional.linear(x, gpu_weight) for x in inputs]
    for x, ref in zip(inputs, references):
        cpu_reference_check(x, weight, ref)
    output = torch.empty_like(references[0])
    eviction = torch.empty(suite["flush_mib"]*1024**2, dtype=torch.uint8, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    methods, reports = {}, {}
    try:
        for kind in suite["methods"]:
            if not eligible(kind, n, k):
                reports[kind] = {"status": "unsupported_shape"}
                continue
            backend = Native(kind, weight, payload["table"], inputs[0], output)
            methods[kind] = backend
            options = backend.options() if kind == "fp16" else candidates(kind, n, k, rows, sms, suite["quick"])
            if kind == "fp16" and (n, k, rows) in dense_choices:
                options = [dense_choices[n, k, rows]]
            elif kind == "fp16" and suite["quick"]:
                options = [next(c for c in options if c[0] == layout) for layout in sorted({c[0] for c in options})]
            valid, rejected = [], []
            for option in options:
                try:
                    backend.configure(option)
                except RuntimeError as error:
                    if not unavailable(error):
                        raise
                    rejected.append({"config": option, "error": str(error)})
                    continue
                checks = []
                for x, expected in zip(inputs, references):
                    output.fill_(float("nan"))
                    backend.run(x, output)
                    checks.append(quality(output, expected))
                if not all(q["passed"] for q in checks):
                    rejected.append({"config": option, "quality": checks})
                    continue
                times = measure(lambda: backend.run(inputs[0], output), output, eviction,
                                3, 2, min(20, suite["settle_ms"]))
                q = quality(output, references[0])
                if q["passed"]:
                    valid.append({"config": option, "tuning_us": statistics.median(times), "quality": checks+[q]})
                else:
                    rejected.append({"config": option, "quality": [q]})
            if not valid:
                raise RuntimeError(f"No numerically valid {kind} candidate: {rejected}")
            # Confirm the top three independently before freezing a selection.
            for candidate in sorted(valid, key=lambda r: r["tuning_us"])[:3]:
                backend.configure(candidate["config"])
                candidate["confirmation_us"] = statistics.median(measure(lambda: backend.run(inputs[1], output),
                    output, eviction, 5, 2, min(50, suite["settle_ms"])))
                if not quality(output, references[1])["passed"]:
                    raise RuntimeError(f"{kind} confirmation failed")
            best = min((c for c in valid if "confirmation_us" in c), key=lambda r: r["confirmation_us"])
            backend.configure(best["config"])
            if kind == "fp16":
                dense_choices[n, k, rows] = best["config"]
            reports[kind] = {"status": "passed", "selected": best, "candidates": valid, "rejected": rejected,
                             "rounds_us": [], "direct_us": [], **backend.memory(),
                             "input_output_bytes": 2*rows*(n+k), "library_versions": backend.versions()}
        rng = random.Random(19)
        for _ in range(suite["rounds"]):
            order = list(methods); rng.shuffle(order)
            for kind in order:
                backend, record = methods[kind], reports[kind]
                backend.configure(record["selected"]["config"])
                record["rounds_us"].append(measure(lambda: backend.run(inputs[0], output), output, eviction,
                    suite["samples"], suite["warmup"], suite["settle_ms"]))
                if not quality(output, references[0])["passed"]:
                    raise RuntimeError(f"{kind} timed output failed validation")
        for kind, backend in methods.items():
            backend.configure(reports[kind]["selected"]["config"])
            reports[kind]["direct_us"] = measure(lambda: backend.run(inputs[0], output), output, eviction,
                min(10, suite["samples"]), suite["warmup"], suite["settle_ms"], graph=False)
            if not quality(output, references[0])["passed"]:
                raise RuntimeError(f"{kind} direct timed output failed validation")
    finally:
        for backend in methods.values():
            backend.close()
    return {"shape": [n, k], "rows": rows, "sparsity": payload["sparsity"],
            "distinct_fp16_values": payload["distinct_fp16_values"], "methods": reports,
            "source": {k: v for k, v in payload.get("source", {}).items() if k != "config"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, default=ROOT/"suites/smoke.json")
    p.add_argument("--out", type=Path, default=Path("runs/matmul"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    suite = load_suite(args.suite)
    count = len(suite["matrices"])*len(suite["sparsities"])*len(suite["seeds"])*len(suite["rows"])
    if args.dry_run:
        print(json.dumps({"cases": count, "methods": suite["methods"], "suite": suite}, indent=2))
        return
    if not torch.cuda.is_available():
        p.error("A CUDA GPU is required; --dry-run and CPU tests work locally")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    out = new_directory(args.out, "matmul")
    report = {"status": "running", "suite": suite, "expected_cases": count, "cases": [],
              "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "sources": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in ROOT.rglob("*") if f.is_file() and "build" not in f.relative_to(ROOT).parts and "__pycache__" not in f.parts},
              "scope": "Matrix GPU latency; same FP16-rounded current CoDeQ weights. Packing, uploads, tuning, and CPU submission excluded. Required conversions/reductions included. Memory is per-backend payload, not process VRAM; reference/other-backend tensors excluded."}
    report["quantizer_sources"] = {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                                   for module in (codeq.quantization, codeq.config, codeq.quantizers)}
    report["native_binaries"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/"build").glob("*.so")}
    metadata = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True)
    (out/"nvidia-smi.txt").write_text(metadata.stdout+metadata.stderr)
    for command in (["git", "rev-parse", "HEAD"], ["nvcc", "--version"]):
        try:
            result = subprocess.run(command, capture_output=True, text=True)
            report[" ".join(command)] = result.stdout+result.stderr
        except FileNotFoundError:
            report[" ".join(command)] = "unavailable"
    write(out/"run.json", report)
    choices = {}
    try:
        specifications = [(n, k, s, seed) for n, k in suite["matrices"] for s in suite["sparsities"] for seed in suite["seeds"]]
        for index, spec in enumerate(specifications):
            payload = synthetic(*spec)
            digest = save(payload, out/f"matrix_{index:03}.pt")
            for rows in suite["rows"]:
                result = benchmark_case(payload, rows, suite, choices)
                result.update({"fixture": f"matrix_{index:03}.pt", "fixture_sha256": digest})
                report["cases"].append(result)
                write(out/"run.json", report)
                print(f"Completed {len(report['cases'])}/{count}: {result['shape']}, rows={rows}", flush=True)
        report["status"] = "complete"
    except Exception as error:
        report.update({"status": "failed", "error": str(error)})
        raise
    finally:
        write(out/"run.json", report)
    print(out)


if __name__ == "__main__":
    main()
