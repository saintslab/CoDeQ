import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.matmul.run import ROOT, load_suite
from benchmarks.matmul.summarize import summarize


def completed_run(path):
    payload = b"fixture"
    (path/"matrix.pt").write_bytes(payload)
    report = {"status": "complete", "expected_cases": 1,
        "suite": {"methods": ["fp16"], "rounds": 2, "samples": 3},
        "cases": [{"fixture": "matrix.pt", "fixture_sha256": hashlib.sha256(payload).hexdigest(),
            "shape": [256, 256], "rows": 8, "sparsity": .8, "distinct_fp16_values": 15,
            "methods": {"fp16": {"status": "passed", "selected": {"quality": [{"passed": True}]*3},
                "rounds_us": [[1, 2, 3], [2, 3, 4]], "direct_us": [3, 4, 5],
                "stored_weight_bytes": 131072, "workspace_bytes": 16, "input_output_bytes": 8192}}}]}
    (path/"run.json").write_text(json.dumps(report))
    return report


def test_summary_is_derived_from_raw_samples_and_real_allocations(tmp_path):
    completed_run(tmp_path)
    row = summarize(tmp_path)[0]
    assert row["median_us"] == 2.5 and row["round_min_us"] == 2 and row["round_max_us"] == 3
    assert row["total_bytes"] == 131072+16+8192
    assert {path.name for path in tmp_path.iterdir()} == {"matrix.pt", "run.json", "comparison.csv"}


@pytest.mark.parametrize("corruption", ["incomplete", "samples", "direct_samples", "checks", "failed", "memory", "fixture"])
def test_summary_rejects_unpublishable_results(tmp_path, corruption):
    report = completed_run(tmp_path)
    method = report["cases"][0]["methods"]["fp16"]
    if corruption == "incomplete": report["status"] = "running"
    if corruption == "samples": method["rounds_us"][0].pop()
    if corruption == "direct_samples": method["direct_us"].pop()
    if corruption == "checks": method["selected"]["quality"] = []
    if corruption == "failed": method["selected"]["quality"][0]["passed"] = False
    if corruption == "memory": method["input_output_bytes"] += 2
    if corruption == "fixture": (tmp_path/"matrix.pt").write_bytes(b"changed")
    (tmp_path/"run.json").write_text(json.dumps(report))
    with pytest.raises(ValueError): summarize(tmp_path)


def test_bundled_suites_declare_all_five_backends():
    for path in (ROOT/"suites").glob("*.json"):
        suite = load_suite(path)
        assert set(suite["methods"]) == {"fp16", "cusparse", "marlin", "flash", "spinfer"}
        assert set(suite["rows"]) == ({8} if path.stem == "paper_t8" else {8, 128})
