"""Hugging Face BERT construction, called lazily by codeq.models.build."""
from pathlib import Path

from transformers import BertConfig as HFBertConfig, BertForQuestionAnswering

from codeq.models.registry import get_model_spec


def from_config(values):
    """Rebuild a checkpoint's architecture without downloading pretrained weights."""
    config = HFBertConfig.from_dict(values)
    config._attn_implementation = "eager"
    config.return_dict = False  # Tracing receives just the two logit tensors.
    return BertForQuestionAnswering(config)


def build(cfg):
    if not cfg.pretrained:
        return from_config({})
    model = BertForQuestionAnswering.from_pretrained(
        get_model_spec(cfg).checkpoint, revision=cfg.model_revision,
        cache_dir=str(Path(cfg.data_dir) / "huggingface"), attn_implementation="eager",
    )
    model.config.return_dict = False
    return model
