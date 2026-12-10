"""Validate a completed run and regenerate comparison tables (standard library only)."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def quantile(values, q):
    values = sorted(values)
    point = q*(len(values)-1)
    low = math.floor(point)
    return values[low] + (values[min(low+1, len(values)-1)]-values[low])*(point-low)


def summarize(path):
    path = Path(path)
    report = json.loads((path/"run.json").read_text())
    if report["status"] != "complete" or len(report["cases"]) != report["expected_cases"]:
        raise ValueError("Incomplete or failed run")
    rows, seen = [], set()
    for case in report["cases"]:
        key = case["fixture"], case["rows"]
        if key in seen or Path(case["fixture"]).name != case["fixture"]:
            raise ValueError("Duplicate case or invalid fixture path")
        seen.add(key)
        if hashlib.sha256((path/case["fixture"]).read_bytes()).hexdigest() != case["fixture_sha256"]:
            raise ValueError("Fixture hash mismatch")
        if set(case["methods"]) != set(report["suite"]["methods"]):
            raise ValueError("Missing method")
        n, k = case["shape"]
        source = case.get("source", {})
        for kind, record in case["methods"].items():
            row = {"fixture": case["fixture"], "N": n, "K": k, "T": case["rows"],
                   "sparsity": case["sparsity"], "distinct_fp16_values": case["distinct_fp16_values"],
                   "method": kind, "status": record["status"], "seed": source.get("seed", ""),
                   "target_sparsity": source.get("target_sparsity", ""), "layer": source.get("layer", "")}
            metrics = {name: "" for name in ("median_us", "p10_us", "p90_us", "round_min_us", "round_max_us",
                        "direct_median_us", "stored_weight_bytes", "workspace_bytes", "input_output_bytes", "total_bytes")}
            if record["status"] == "passed":
                rounds = record["rounds_us"]
                if (len(rounds) != report["suite"]["rounds"]
                        or any(len(values) != report["suite"]["samples"] for values in rounds)
                        or len(record["direct_us"]) != min(10, report["suite"]["samples"])
                        or len(record["selected"]["quality"]) != 3
                        or not all(q["passed"] for q in record["selected"]["quality"])):
                    raise ValueError("Incomplete or invalid measurements")
                values = [x for r in rounds for x in r]
                if any(not math.isfinite(x) or x <= 0 for x in values+record["direct_us"]):
                    raise ValueError("Invalid timing sample")
                for field in ("stored_weight_bytes", "workspace_bytes", "input_output_bytes"):
                    if type(record[field]) is not int or record[field] < 0:
                        raise ValueError("Invalid memory allocation count")
                    metrics[field] = record[field]
                if record["input_output_bytes"] != 2*case["rows"]*(n+k):
                    raise ValueError("Input/output accounting mismatch")
                metrics.update({"median_us": statistics.median(values), "p10_us": quantile(values, .1),
                    "p90_us": quantile(values, .9), "round_min_us": min(map(statistics.median, rounds)),
                    "round_max_us": max(map(statistics.median, rounds)),
                    "direct_median_us": statistics.median(record["direct_us"]),
                    "total_bytes": sum(record[f] for f in ("stored_weight_bytes", "workspace_bytes", "input_output_bytes"))})
            elif record["status"] != "unsupported_shape":
                raise ValueError("Failed/unknown method status")
            rows.append({**row, **metrics})
    if not rows:
        raise ValueError("Empty report")
    with (path/"comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    rows = summarize(args.run)
    print(f"Validated {len(rows)} method/cases: {args.run/'comparison.csv'}")


if __name__ == "__main__":
    main()
