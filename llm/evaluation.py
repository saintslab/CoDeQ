"""Answer-span decoding and standard SQuAD 1.1 EM / token-overlap F1.

Metric convention: https://rajpurkar.github.io/SQuAD-explorer/
Reference scorer: https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v1.1.py
"""
from collections import Counter, defaultdict
import re
import string

import numpy as np
import torch
from torch.nn.utils import parametrize


def normalize(answer):
    answer = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", answer).split())


def score(predictions, examples):
    examples = list(examples)
    ids = [example["id"] for example in examples]
    if not ids or len(set(ids)) != len(ids) or set(predictions) != set(ids):
        raise ValueError("SQuAD predictions must match every unique evaluation example")
    exact_match = f1 = 0.0
    for example in examples:
        predicted = normalize(predictions[example["id"]])
        prediction_tokens = predicted.split()
        matches, overlaps = [], []
        for reference in example["answers"]["text"] or [""]:
            reference = normalize(reference)
            tokens = reference.split()
            common = sum((Counter(prediction_tokens) & Counter(tokens)).values())
            matches.append(float(predicted == reference))
            overlaps.append(2 * common / (len(prediction_tokens) + len(tokens)) if common else 0.0)
        exact_match += max(matches)
        f1 += max(overlaps)
    return {"exact_match": 100 * exact_match / len(examples), "f1": 100 * f1 / len(examples)}


def postprocess(examples, features, start_logits, end_logits, *, n_best_size=20, max_answer_length=30):
    if len(features) != len(start_logits) or len(features) != len(end_logits):
        raise ValueError("SQuAD logits must align with evaluation features")
    by_example = defaultdict(list)
    for index, example_id in enumerate(features["example_id"]):
        by_example[example_id].append(index)
    predictions = {}
    for example in examples:
        best_score, answer = -float("inf"), ""
        for index in by_example[example["id"]]:
            offsets = features[index]["offset_mapping"]
            starts = np.argsort(start_logits[index])[-n_best_size:][::-1]
            ends = np.argsort(end_logits[index])[-n_best_size:][::-1]
            for start in starts:
                for end in ends:
                    if (start >= len(offsets) or end >= len(offsets) or offsets[start] is None
                            or offsets[end] is None or end < start or end - start + 1 > max_answer_length):
                        continue
                    begin, finish = offsets[start][0], offsets[end][1]
                    value = float(start_logits[index, start] + end_logits[index, end])
                    if finish > begin and value > best_score:
                        best_score, answer = value, example["context"][begin:finish]
        predictions[example["id"]] = answer
    return predictions


def autocast(cfg, device):
    return torch.autocast(device.type, dtype=torch.float16 if cfg.precision == "fp16" else torch.bfloat16,
                          enabled=cfg.precision != "fp32")


@torch.no_grad()
def evaluate(model, data, cfg, device):
    model.eval()
    starts, ends = [], []
    loss_sum, count = 0.0, 0
    with parametrize.cached():
        for batch in data.eval_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with autocast(cfg, device):
                output = model(**batch, return_dict=True)
            if not all(bool(torch.isfinite(value).all()) for value in (output.loss, output.start_logits, output.end_logits)):
                raise FloatingPointError("Nonfinite SQuAD evaluation outputs")
            size = batch["input_ids"].shape[0]
            loss_sum += float(output.loss) * size
            count += size
            starts.append(output.start_logits.float().cpu().numpy())
            ends.append(output.end_logits.float().cpu().numpy())
    if not count:
        raise ValueError("SQuAD validation loader must contain at least one batch")
    predictions = postprocess(data.examples, data.features, np.concatenate(starts), np.concatenate(ends),
                              n_best_size=cfg.n_best_size, max_answer_length=cfg.max_answer_length)
    return score(predictions, data.examples) | {"eval_loss": loss_sum / count}, predictions
