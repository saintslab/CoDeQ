"""SQuAD 1.1 train/validation features with overlapping context windows.

Preprocessing follows Hugging Face's extractive-QA example:
https://github.com/huggingface/transformers/tree/v4.57.1/examples/pytorch/question-answering
"""
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, default_data_collator

from codeq.models.registry import get_model_spec


@dataclass
class SquadData:
    train_loader: DataLoader
    eval_loader: DataLoader
    examples: object
    features: object


def prepare_features(examples, tokenizer, max_seq_length, doc_stride, *, evaluation=False):
    if not tokenizer.is_fast or tokenizer.padding_side != "right":
        raise ValueError("BERT/SQuAD requires a fast tokenizer with right padding")
    questions = [question.lstrip() for question in examples["question"]]
    features = tokenizer(
        questions, examples["context"], truncation="only_second",
        max_length=max_seq_length, stride=doc_stride, padding="max_length",
        return_overflowing_tokens=True, return_offsets_mapping=True,
    )
    mapping = features.pop("overflow_to_sample_mapping")
    offsets = features.pop("offset_mapping")
    starts, ends, example_ids, context_offsets = [], [], [], []
    for index, sample in enumerate(mapping):
        sequence_ids = features.sequence_ids(index)
        cls = features["input_ids"][index].index(tokenizer.cls_token_id)
        context = [i for i, sequence in enumerate(sequence_ids) if sequence == 1]
        answers = examples["answers"][sample]
        start = end = cls
        if context and answers["answer_start"]:
            first, last = context[0], context[-1]
            begin = answers["answer_start"][0]
            finish = begin + len(answers["text"][0])
            if offsets[index][first][0] <= begin and offsets[index][last][1] >= finish:
                while first <= last and offsets[index][first][0] <= begin:
                    first += 1
                while last >= context[0] and offsets[index][last][1] >= finish:
                    last -= 1
                start, end = first - 1, last + 1
        starts.append(start)
        ends.append(end)
        if evaluation:
            example_ids.append(examples["id"][sample])
            context_offsets.append([offset if sequence == 1 else None
                                    for offset, sequence in zip(offsets[index], sequence_ids)])
    features["start_positions"], features["end_positions"] = starts, ends
    if evaluation:
        features["example_id"], features["offset_mapping"] = example_ids, context_offsets
    return dict(features)


def loaders(cfg):
    cache = str(Path(cfg.data_dir) / "huggingface")
    tokenizer = AutoTokenizer.from_pretrained(
        get_model_spec(cfg).checkpoint, revision=cfg.model_revision, cache_dir=cache, use_fast=True,
    )
    raw = load_dataset("rajpurkar/squad", revision=cfg.dataset_revision, cache_dir=cache)
    train, examples = raw["train"], raw["validation"]
    if cfg.max_train_samples:
        train = train.shuffle(seed=cfg.seed).select(range(min(cfg.max_train_samples, len(train))))
    if cfg.max_eval_samples:
        examples = examples.select(range(min(cfg.max_eval_samples, len(examples))))
    options = {"tokenizer": tokenizer, "max_seq_length": cfg.max_seq_length, "doc_stride": cfg.doc_stride}
    train_features = train.map(prepare_features, batched=True, remove_columns=train.column_names,
                               fn_kwargs=options, desc="Tokenizing SQuAD train")
    features = examples.map(prepare_features, batched=True, remove_columns=examples.column_names,
                            fn_kwargs=options | {"evaluation": True}, desc="Tokenizing SQuAD validation")
    options = {"num_workers": cfg.workers, "pin_memory": cfg.device.startswith("cuda"),
               "collate_fn": default_data_collator}
    if cfg.workers:
        options["prefetch_factor"] = cfg.prefetch_factor
    # Workers restart each epoch; the trainer restores the global shuffle/worker RNG.
    return SquadData(
        DataLoader(train_features, batch_size=cfg.batch_size, shuffle=True, **options),
        DataLoader(features.remove_columns(["example_id", "offset_mapping"]),
                   batch_size=cfg.eval_batch_size, shuffle=False, **options),
        examples, features,
    )
