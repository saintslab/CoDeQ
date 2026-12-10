"""Offline BERT/SQuAD sanity checks; no pretrained weights or datasets are fetched."""
import json
import math
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from codeq.config import BASE_CONFIGS, BertConfig, Config, config_from_dict, load_config, load_recipe, validate
from codeq.utils.experiments import completed_runs, read_run, run_trial, save_json
from codeq.utils.profiles import PROFILES, PROFILE_PATHS


def test_bert_config_does_not_extend_vision_recipes():
    cfg = config_from_dict(asdict(BertConfig()))
    assert cfg == BASE_CONFIGS["bert_base"] and isinstance(cfg, BertConfig)
    assert "max_seq_length" not in asdict(Config())
    assert "warmup_ratio" not in asdict(Config())
    validate(cfg)
    with pytest.raises(ValueError, match="Unknown config fields"):
        config_from_dict(asdict(Config()) | {"max_seq_length": 384})


@pytest.mark.parametrize("overrides", [
    {"model_revision": "main"}, {"dataset_revision": "main"}, {"max_seq_length": 513},
    {"doc_stride": 384}, {"eval_batch_size": 0}, {"max_eval_samples": -1},
    {"warmup_ratio": 1.0}, {"warmup_epochs": 1}, {"schedule": "cosine_epoch"},
    {"channels_last": True}, {"act_quantizer": "lsq"},
])
def test_invalid_bert_settings_fail_before_training(overrides):
    with pytest.raises(ValueError):
        validate(replace(BertConfig(), **overrides))


def test_bert_paper_plan_replays_all_six_seeds(tmp_path):
    root = Path(__file__).resolve().parents[1]
    plan = "sweeps/main/bert_base_squad.json"
    result = subprocess.run([sys.executable, "-S", "sweep.py", "run", plan,
                             "--out_dir", str(tmp_path / "runs"), "--dry-run"], cwd=root,
                            check=True, capture_output=True, text=True)
    trials = json.loads(result.stdout)["trials"]
    assert len(trials) == 6
    expected = {(name, seed) for name, cfg in PROFILES.items() if isinstance(cfg, BertConfig)
                for seed in load_recipe(PROFILE_PATHS[name])[1]}
    assert {(trial["profile"], trial["config"]["seed"]) for trial in trials} == expected
    assert {(trial["config"]["learn_bits"], trial["config"]["bop_cost_lambda"])
            for trial in trials} == {(False, 10), (True, 10)}
    assert not (tmp_path / "runs").exists()
    subprocess.run([sys.executable, "-S", "-m", "llm", "--help"], cwd=root,
                   check=True, capture_output=True, text=True)


def test_vision_cli_keeps_language_recipes_out_of_its_training_path(tmp_path):
    root = Path(__file__).resolve().parents[1]
    directory = tmp_path / "bert-run"
    directory.mkdir()
    save_json(directory / "config.json", asdict(BertConfig()))
    bert_profile = next(name for name, cfg in PROFILES.items() if isinstance(cfg, BertConfig))
    command = [sys.executable, "-S", "train.py"]
    for arguments in (["--base", "bert_base"], ["--profile", bert_profile],
                      ["--config", str(directory / "config.json")],
                      ["--resume", str(directory)], ["--resume", str(directory / "last.pt")]):
        result = subprocess.run(command + arguments, cwd=root, capture_output=True, text=True)
        assert result.returncode != 0 and "python -m llm" in result.stderr
        assert "ModuleNotFoundError" not in result.stderr
    help_text = subprocess.run(command + ["--help"], cwd=root, check=True,
                               capture_output=True, text=True).stdout
    assert "bert_base" not in help_text and "--profile" in help_text
    listing = subprocess.run(command + ["--list"], cwd=root, check=True,
                             capture_output=True, text=True).stdout
    assert "resnet20_cifar10" in listing and bert_profile not in listing


@pytest.fixture
def tokenizer(tmp_path):
    transformers = pytest.importorskip("transformers")
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "who", "where", "is", "the",
                  "cat", "dog", "sat", "on", "mat", "and", "alice", "bob", "home", "?", "."]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocabulary) + "\n")
    return transformers.BertTokenizerFast(vocab_file=str(path), do_lower_case=True)


def test_overflow_labels_and_span_decoding_ignore_question_and_padding(tokenizer):
    datasets = pytest.importorskip("datasets")
    from llm.data import prepare_features
    from llm.evaluation import postprocess, score

    context = " ".join(["cat"] * 20 + ["alice"] + ["dog"] * 10)
    examples = datasets.Dataset.from_dict({"id": ["long"], "question": ["who ?"], "context": [context],
                                         "answers": [{"text": ["alice"], "answer_start": [context.index("alice")]}]})
    features = datasets.Dataset.from_dict(prepare_features(examples[:], tokenizer, 16, 4, evaluation=True))
    assert len(features) > 1
    starts = np.full((len(features), 16), -20.0)
    ends = starts.copy()
    cls_count = answer_count = 0
    for index, feature in enumerate(features):
        start, end = feature["start_positions"], feature["end_positions"]
        if start == 0:
            cls_count += 1
        else:
            answer_count += 1
            assert context[feature["offset_mapping"][start][0]:feature["offset_mapping"][end][1]] == "alice"
            starts[index, start], ends[index, end] = 10, 10
        for token, offset in enumerate(feature["offset_mapping"]):
            if offset is None:
                starts[index, token] = ends[index, token] = 100  # Question/special/padding tokens cannot win.
    assert cls_count and answer_count
    predictions = postprocess(examples, features, starts, ends, max_answer_length=2)
    assert predictions == {"long": "alice"}
    assert score(predictions, examples) == {"exact_match": 100.0, "f1": 100.0}
    with pytest.raises(ValueError, match="align"):
        postprocess(examples, features, starts[:-1], ends)


def test_squad_scoring_normalization_multiple_references_and_partial_overlap():
    pytest.importorskip("transformers")
    from llm.evaluation import score

    examples = [{"id": "one", "answers": {"text": ["wrong", "The Cat."]}},
                {"id": "two", "answers": {"text": ["cat dog"]}}]
    assert score({"one": "cat", "two": "dog mat"}, examples) == {"exact_match": 50.0, "f1": 75.0}
    with pytest.raises(ValueError, match="every unique"):
        score({"one": "cat"}, examples)


def test_bert_requires_native_bf16_on_cuda(monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    from contextlib import nullcontext
    from llm.train import run

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: including_emulation)
    with pytest.raises(RuntimeError, match="use fp16 for a T4"):
        run(BertConfig())
    with pytest.raises(ValueError, match="requires CUDA"):
        run(replace(BertConfig(), device="cpu", precision="fp16"))


def test_bert_bops_are_linear_macs_per_sequence():
    pytest.importorskip("transformers")
    from codeq import quantization
    from codeq.utils import metrics
    from llm.models import from_config

    model = from_config({"vocab_size": 20, "hidden_size": 16, "num_hidden_layers": 1,
                         "num_attention_heads": 2, "intermediate_size": 32}).eval()
    cfg = replace(BertConfig(), learn_bits=False, bit_backward="ste", input_act_bits=8, act_bits=8,
                  bop_cost_lambda=0.0)
    quantization.attach(model, cfg)
    tokens = torch.ones((1, 24), dtype=torch.long)
    tracker = metrics.tracker(model, (tokens, tokens, torch.zeros_like(tokens)), include=(nn.Linear,))
    linear_weights = sum(module.weight.numel() for module in model.modules() if isinstance(module, nn.Linear))
    baseline = tracker.track()["unstructured_bops"]["baseline"]
    assert float(baseline) == 24 * linear_weights * 32 * 32
    row = metrics.measure(model, tracker)
    assert row["bops"] == pytest.approx(100 * 4 * 8 / (32 * 32) * (1 - row["sparsity"] / 100), rel=1e-5)
    assert all(layer["weight_bits"] == 4 and layer["act_bits"] == 8 for layer in row["layers"].values())


@pytest.fixture
def tiny_bert(monkeypatch, tmp_path, tokenizer):
    datasets = pytest.importorskip("datasets")
    from torch.utils.data import DataLoader
    from transformers import default_data_collator
    from llm import train
    from llm.data import SquadData, prepare_features
    from llm.models import from_config

    examples = datasets.Dataset.from_dict({
        "id": ["a", "b", "c", "d"], "question": ["who ?"] * 4,
        "context": ["alice sat on the mat .", "bob is home .", "the cat sat .", "the dog is home ."],
        "answers": [{"text": [text], "answer_start": [position]} for text, position in
                    (("alice", 0), ("bob", 0), ("cat", 4), ("dog", 4))],
    })

    def loaders(cfg):
        features = datasets.Dataset.from_dict(prepare_features(examples[:], tokenizer, cfg.max_seq_length,
                                                               cfg.doc_stride, evaluation=True))
        inputs = features.remove_columns(["example_id", "offset_mapping"])
        return SquadData(DataLoader(inputs, batch_size=cfg.batch_size, shuffle=True,
                                    collate_fn=default_data_collator),
                         DataLoader(inputs, batch_size=cfg.eval_batch_size, collate_fn=default_data_collator),
                         examples, features)

    model_config = {"vocab_size": len(tokenizer), "hidden_size": 16, "num_hidden_layers": 1,
                    "num_attention_heads": 2, "intermediate_size": 32, "max_position_embeddings": 32,
                    "hidden_dropout_prob": 0.2, "attention_probs_dropout_prob": 0.2}
    monkeypatch.setattr(train.data, "loaders", loaders)
    monkeypatch.setattr(train.models, "build", lambda cfg: from_config(model_config))

    def configure(cfg):
        return replace(cfg, pretrained=False, epochs=2, batch_size=2, accum_steps=2, eval_batch_size=2,
                       workers=0, max_seq_length=24, doc_stride=4, precision="fp32", device="cpu",
                       warmup_ratio=0.25, out_dir=str(tmp_path), lr=2e-4,
                       bop_cost_lambda=0.5 if cfg.bop_cost_lambda else 0.0)

    return configure


@pytest.mark.parametrize("recipe", [
    pytest.param(cfg, id=name) for name, cfg in PROFILES.items() if isinstance(cfg, BertConfig)
])
def test_bert_recipes_train_and_report_with_linear_only_bops(tiny_bert, recipe):
    from llm.train import run

    cfg = tiny_bert(recipe)
    result = run_trial(cfg, "bert-smoke")
    assert all(math.isfinite(result[key]) for key in ("f1", "exact_match", "eval_loss", "train_loss", "bops"))
    directory = Path(result["run_dir"])
    assert directory.name.startswith(f"seed_{cfg.seed}_")
    loaded, summary, history = read_run(directory)
    assert loaded == cfg and summary["complete"] and len(history) == cfg.epochs
    assert "top1" not in summary
    assert len(summary["layers"]) == 7
    assert all("embeddings" not in name and "LayerNorm" not in name for name in summary["layers"])
    assert not (directory / "tokenizer").exists()
    assert not (directory / "model_config.json").exists()
    assert set(json.loads((directory / "predictions.json").read_text())) == {"a", "b", "c", "d"}
    assert load_config(directory / "config.json") == cfg
    checkpoint = torch.load(directory / "last.pt", weights_only=False)
    assert {"rng", "optimizer", "scheduler", "scaler", "model_config"} <= checkpoint.keys()
    assert checkpoint["model_config"]["hidden_size"] == 16
    assert not any("parametrizations" in name for name in checkpoint["model"] if "embeddings" in name)
    assert run(cfg, "bert-smoke")["run_dir"] != result["run_dir"]
    assert ("resource_cost" in checkpoint) == bool(cfg.bop_cost_lambda)
    if cfg.method == "codeq" and not cfg.learn_bits:
        assert result["mean_bits"] == cfg.w_bits


def test_bert_resume_recovers_rng_history_and_architecture(tiny_bert, monkeypatch):
    from llm import train

    cfg = tiny_bert(BertConfig(gradient_checkpointing=True))
    whole = train.run(cfg, "whole")
    original, calls = train.train_epoch, 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated disconnect")
        return original(*args, **kwargs)

    monkeypatch.setattr(train, "train_epoch", interrupt)
    with pytest.raises(RuntimeError, match="disconnect"):
        train.run(cfg, "interrupted")
    interrupted = next((Path(cfg.out_dir) / "interrupted").iterdir())
    with (interrupted / "history.jsonl").open("a") as history:
        history.write('{"epoch": 2, "stale": true}\n{"broken"')
    (interrupted / "metadata.json").unlink()
    (interrupted / "summary.json").write_text('{"stale": true}')
    monkeypatch.setattr(train, "train_epoch", original)
    monkeypatch.setattr(train.models, "build", lambda cfg: pytest.fail("resume downloaded/rebuilt pretrained weights"))
    resumed = train.run(cfg, resume=interrupted)
    assert resumed["run_dir"] == str(interrupted)
    a = torch.load(Path(whole["run_dir"]) / "last.pt", weights_only=False)
    b = torch.load(interrupted / "last.pt", weights_only=False)
    assert a["scheduler"] == b["scheduler"] and a["scaler"] == b["scaler"]
    assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    for key in ("train_loss", "eval_loss", "f1", "exact_match", "bops"):
        assert a["metrics"][key] == b["metrics"][key]
    assert len(read_run(interrupted)[2]) == cfg.epochs
    with pytest.raises(ValueError, match="training settings"):
        train.run(replace(cfg, lr=cfg.lr * 2), resume=interrupted)
    with pytest.raises(ValueError, match="last.pt"):
        train.run(cfg, resume=interrupted / "best.pt")


def test_bert_native_results_use_final_f1_and_all_recipe_seeds(tmp_path):
    cfg = BertConfig(epochs=2)
    recipe = tmp_path / "recipe.json"
    values = asdict(cfg)
    values.pop("seed")
    save_json(recipe, values | {"seeds": [1, 2, 3]})
    _, seeds = load_recipe(recipe)
    for seed, f1 in zip(seeds, (80., 82., 84.)):
        directory = tmp_path / "runs" / str(seed)
        directory.mkdir(parents=True)
        save_json(directory / "config.json", asdict(replace(cfg, seed=seed)))
        history = [{"epoch": epoch, "f1": f1 if epoch == 2 else 99., "exact_match": f1 - 5,
                    "bops": 2., "sparsity": 50., "mean_bits": 4.} for epoch in (1, 2)]
        history[-1]["completed_at"] = 1000. + seed
        (directory / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
        save_json(directory / "summary.json", history[-1] | {"complete": True, "best": history[0]})
    group, = completed_runs([tmp_path / "runs"])
    assert [item[0].seed for item in group] == seeds
    assert [item[2]["f1"] for item in group] == [80., 82., 84.]
    assert [item[2]["exact_match"] for item in group] == [75., 77., 79.]
    assert all(item[2]["epoch"] == cfg.epochs and "top1" not in item[2] for item in group)
    assert all(item[2]["best"]["f1"] == 99. for item in group)
