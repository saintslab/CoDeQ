"""Experiment schema, starting recipes, config loading and validation."""
import json
import math
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from codeq.models.registry import MODELS, get_model_spec

QUANTIZER_VARIANTS = ("deadzone_clamped", "magnitude_uniform_sigmoid")
RUNTIME_FIELDS = {"data_dir", "out_dir", "device", "workers", "wandb", "wandb_project", "wandb_entity", "imagenet_scratch_dir"}


@dataclass(frozen=True)
class Config:
    # Supported models and datasets live in codeq/models/registry.py.
    model: str = "resnet20"
    # cifar10 | imagenet
    dataset: str = "cifar10"
    data_dir: str = "data"
    cifar10_randaugment: bool = True
    # Pretrained weights follow the model registry.
    pretrained: bool = False
    epochs: int = 100
    batch_size: int = 128
    accum_steps: int = 1

    workers: int = 4
    prefetch_factor: int = 2
    precision: str = "fp32"  # fp32 | bf16; model parameters and evaluation stay FP32.
    channels_last: bool = False
    cudnn_benchmark: bool = False
    cuda_prefetch: bool = False  # ImageNet: transfer uint8 batches, normalize/erase on the GPU.
    imagenet_backend: str = ""  # Empty: regular pipeline. ImageNet entry point: dali | pytorch.
    imagenet_cache_validation: bool = False  # Cache deterministic validation crops in host RAM.
    imagenet_randaugment: str = "auto"  # auto | on | off; auto follows the model recipe.
    imagenet_random_erasing: str = "auto"  # auto | on | off.
    imagenet_scratch_dir: str = ""  # Optional node-local copy; never changes preprocessing.

    optimizer: str = "sgd"
    optimizer_impl: str = "auto"  # auto | foreach | fused; all use FP32 parameters and gradients.
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    # Disable decay on normalization and bias parameters for transformer recipes.
    decay_norm_bias: bool = True
    schedule: str = "cosine_epoch"
    warmup_epochs: int = 0  # warmup_cosine_step only.

    # Optional fine-tuning settings, shared by the ImageNet transformer recipes.
    min_lr_ratio: float = 0.0
    grad_clip: float = 0.0
    label_smoothing: float = 0.0
    drop_path: float = 0.0

    method: str = "codeq"
    quantizer_variant: str = "deadzone_clamped"
    prune_uniform_temperature: float = 20.0  # Sigmoid width = p99 magnitude / temperature.
    w_bits: int = 4
    learn_bits: bool = False
    min_bits: int = 2
    max_bits: int = 8
    init_theta_dz: float = 0.995  # Direct retained-span coordinate.
    init_theta_bit: float = 0.995  # Direct beta/max_bits coordinate; inactive for fixed bits.
    dz_lr: float = 1e-3
    dz_weight_decay: float = 0.0
    bit_lr: float = 1e-3
    bit_backward: str = "ste"  # ste | adjacent
    track_compression_gradients: bool = False
    quantization_diagnostics: bool = False  # Final-epoch reconstruction error and level reachability.

    # Optional joint support/precision cost, normalized by dense FP32 BOPs.
    # Temperature is a multiplier of each layer's initial quantization step.
    bop_cost_lambda: float = 0.0
    bop_cost_temperature: float = 1.0
    bop_cost_detach_weights: bool = False
    bop_cost_density: str = "empirical"  # empirical | retained_span
    bop_cost_continuous_bits: bool = False  # Price the continuous precision in the resource term.

    # activation bitwidth
    input_act_bits: int = 32
    act_bits: int = 32
    act_quantizer: str = "minmax"  # minmax | lsq
    act_signed: str = "auto"  # LSQ only: auto | signed | unsigned

    seed: int = 42
    device: str = "cuda"
    wandb: bool = False
    wandb_project: str = "codeq"
    wandb_entity: str = ""
    out_dir: str = "runs"


@dataclass(frozen=True)
class BertConfig(Config):
    """SQuAD settings for the isolated llm runner; vision recipes keep Config."""
    model: str = "bert_base"
    dataset: str = "squad"
    pretrained: bool = True
    epochs: int = 5
    batch_size: int = 16
    accum_steps: int = 4
    workers: int = 2
    precision: str = "bf16"  # The llm runner also supports FP16 with checkpointed loss scaling.
    optimizer: str = "adamw"
    lr: float = 3e-5
    weight_decay: float = 0.01
    decay_norm_bias: bool = False
    schedule: str = "warmup_linear_step"
    grad_clip: float = 1.0
    learn_bits: bool = True
    bit_backward: str = "adjacent"
    dz_lr: float = 1e-4
    bit_lr: float = 1e-4
    bop_cost_lambda: float = 5.0
    bop_cost_density: str = "retained_span"
    model_revision: str = "86b5e0934494bd15c9632b12f734a8a67f723594"
    dataset_revision: str = "7b6d24c440a36b6815f21b70d25016731768db1f"
    max_seq_length: int = 384
    doc_stride: int = 128
    eval_batch_size: int = 32
    warmup_ratio: float = 0.1
    n_best_size: int = 20
    max_answer_length: int = 30
    max_train_samples: int = 0  # Zero uses the full split; positive values are smoke runs.
    max_eval_samples: int = 0
    gradient_checkpointing: bool = False


# Starting recipes for exploration. These do not identify final paper experiments.
BASE_CONFIGS = {
    "bert_base": BertConfig(),
    "resnet20": Config(),
    "vgg7_hidden_bn": Config(model="vgg7_hidden_bn", optimizer="adamw", lr=1e-3, weight_decay=0.0),
    "simplevit": Config(model="simplevit", optimizer="adamw", lr=1e-3),
    **{
        model: Config(
            model=model, dataset="imagenet", pretrained=True, epochs=100,
            batch_size=64, accum_steps=1,
            optimizer="adamw", lr=5e-5, weight_decay=0.05, decay_norm_bias=False,
            schedule="warmup_cosine_step", warmup_epochs=3, min_lr_ratio=0.01,
            grad_clip=1.0, label_smoothing=0.1, drop_path=0.1,
            dz_lr=1e-4, bit_lr=1e-4,
        )
        for model in ("deit_tiny", "vit_small")
    },
}

# Separate ImageNet starting recipes; regular/CIFAR bases retain their defaults.
IMAGENET_CONFIGS = {
    name: replace(cfg, batch_size=512, workers=4, precision="bf16",
                  channels_last=True, cudnn_benchmark=True,
                  imagenet_backend="dali", imagenet_cache_validation=True, cuda_prefetch=False)
    for name, cfg in BASE_CONFIGS.items() if cfg.dataset == "imagenet"
}


def config_from_dict(values):
    if not isinstance(values, dict):
        raise ValueError("A config must be a JSON object.")
    model = values.get("model", Config.model)
    spec = MODELS.get(model) if isinstance(model, str) else None
    schema = BertConfig if spec is not None and spec.backend == "transformers" else Config
    known = {f.name: f.type for f in fields(schema)}
    unknown = values.keys() - known.keys()
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    for name, value in values.items():
        kind = known[name]
        valid = type(value) in (int, float) if kind is float else type(value) is kind
        if not valid or (kind is float and not math.isfinite(value)):
            raise ValueError(f"Invalid value for {name}: {value!r}")
    return schema(**{name: float(value) if known[name] is float else value
                     for name, value in values.items()})


def seeds_for(values):
    if (not isinstance(values, list) or not values
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in values)
            or len(values) != len(set(values))):
        raise ValueError("seeds must be a nonempty list of unique integers in [0, 2**32)")
    return values


def default_recipe_name(cfg):
    """Name a fresh exploratory run from its model, dataset and weight mode."""
    model = "vgg7" if cfg.model == "vgg7_hidden_bn" else cfg.model
    mode = "dense" if cfg.method == "dense" else "mp" if cfg.learn_bits else f"w{cfg.w_bits}"
    name = f"{model}_{cfg.dataset}_{mode}"
    return name + "_prune_uniform" if cfg.quantizer_variant == "magnitude_uniform_sigmoid" else name


def recipe_name(path):
    """Return the run's recipe name from a saved recipe or a run's config.json."""
    path = Path(path)
    if path.name == "config.json":
        directory = path.resolve().parent
        if re.fullmatch(r"seed_\d+_.+", directory.name):
            return directory.parent.name
    return path.stem


def load_recipe(path):
    """Return the resolved settings and all recorded replication seeds."""
    values = json.loads(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError("A config must be a JSON object.")
    if "seeds" in values and "seed" in values:
        raise ValueError("Use either seed or seeds, not both")
    seeds = seeds_for(values.pop("seeds", [values.get("seed", Config().seed)]))
    return config_from_dict(values | {"seed": seeds[0]}), seeds


def load_config(path):
    """Load one run; a recipe's first saved seed is used unless overridden."""
    return load_recipe(path)[0]


def validate(cfg):
    config_from_dict(asdict(cfg))
    spec = get_model_spec(cfg)
    if spec.backend == "transformers":
        if not isinstance(cfg, BertConfig):
            raise ValueError("BERT requires BertConfig from codeq.config")
        if cfg.schedule != "warmup_linear_step" or cfg.optimizer != "adamw":
            raise ValueError("BERT uses AdamW with warmup_linear_step")
        if cfg.warmup_epochs or not 0 <= cfg.warmup_ratio < 1:
            raise ValueError("BERT uses warmup_ratio in [0, 1), with warmup_epochs=0")
        if not 8 <= cfg.max_seq_length <= 512 or not 0 <= cfg.doc_stride < cfg.max_seq_length - 3:
            raise ValueError("Invalid BERT sequence length or document stride")
        if min(cfg.eval_batch_size, cfg.n_best_size, cfg.max_answer_length) < 1:
            raise ValueError("BERT evaluation batch size and answer limits must be positive")
        if min(cfg.max_train_samples, cfg.max_eval_samples) < 0:
            raise ValueError("BERT sample limits must be nonnegative")
        for revision in (cfg.model_revision, cfg.dataset_revision):
            if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError("BERT model/tokenizer and dataset revisions must be Hub commit hashes")
        if cfg.channels_last or cfg.label_smoothing or cfg.drop_path:
            raise ValueError("Vision augmentation and channels_last are unavailable for BERT")
        if cfg.track_compression_gradients or cfg.quantization_diagnostics or cfg.act_quantizer != "minmax":
            raise ValueError("BERT supports minmax activations without vision-specific diagnostics")
    if cfg.method not in ("dense", "codeq"):
        raise ValueError(f"Unknown method {cfg.method}")
    if cfg.quantizer_variant not in QUANTIZER_VARIANTS:
        raise ValueError(f"Unknown quantizer variant {cfg.quantizer_variant!r}")
    if not 0 <= cfg.init_theta_dz <= 1:
        raise ValueError("init_theta_dz must be in [0, 1]")
    if not (cfg.max_bits > 0 and cfg.min_bits / cfg.max_bits <= cfg.init_theta_bit <= 1):
        raise ValueError("init_theta_bit must be in [min_bits/max_bits, 1]")
    if cfg.quantizer_variant == "magnitude_uniform_sigmoid" and (cfg.method != "codeq" or cfg.learn_bits):
        raise ValueError("Prune + uniform requires fixed bits and method=codeq")
    if cfg.prune_uniform_temperature <= 0:
        raise ValueError("prune_uniform_temperature must be positive")
    if cfg.quantization_diagnostics and (cfg.method != "codeq" or cfg.learn_bits):
        raise ValueError("Quantization diagnostics require fixed-bit CoDeQ or prune + uniform")
    nonnegative = ("lr", "momentum", "weight_decay", "dz_lr", "dz_weight_decay", "bit_lr",
                   "grad_clip", "bop_cost_lambda")
    for name in nonnegative:
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if cfg.bop_cost_temperature <= 0:
        raise ValueError("bop_cost_temperature must be positive")
    if cfg.bit_backward not in ("ste", "adjacent"):
        raise ValueError("bit_backward must be ste or adjacent")
    if cfg.bit_backward == "adjacent" and (cfg.method != "codeq" or not cfg.learn_bits or cfg.min_bits >= cfg.max_bits):
        raise ValueError("Adjacent bit backward requires CoDeQ with multiple learned bit widths")
    if cfg.track_compression_gradients and (cfg.method != "codeq" or not cfg.learn_bits or cfg.optimizer != "sgd"):
        raise ValueError("Compression gradient tracking requires CoDeQ with learned bits and SGD")
    if cfg.bop_cost_density not in ("empirical", "retained_span"):
        raise ValueError("bop_cost_density must be empirical/retained_span")
    if cfg.bop_cost_lambda > 0:
        if cfg.method != "codeq":
            raise ValueError("Joint BOP cost requires CoDeQ or prune + uniform")
        if cfg.dz_weight_decay:
            raise ValueError("Joint BOP cost requires zero compression decay")
    if not 0 <= cfg.min_lr_ratio <= 1 or not 0 <= cfg.label_smoothing <= 1 or not 0 <= cfg.drop_path < 1:
        raise ValueError("min_lr_ratio and label_smoothing must be in [0, 1]; drop_path must be in [0, 1)")
    if cfg.warmup_epochs < 0 or (cfg.schedule == "warmup_cosine_step" and cfg.warmup_epochs > cfg.epochs):
        raise ValueError("warmup_epochs must be nonnegative and cannot exceed epochs for warmup_cosine_step")
    if cfg.schedule == "cosine_epoch" and cfg.warmup_epochs:
        raise ValueError("warmup_epochs requires schedule=warmup_cosine_step")
    schedules = ("warmup_linear_step",) if isinstance(cfg, BertConfig) else ("cosine_epoch", "warmup_cosine_step")
    if cfg.optimizer not in ("sgd", "adam", "adamw") or cfg.schedule not in schedules:
        raise ValueError("Unknown optimizer or schedule")
    if cfg.optimizer_impl not in ("auto", "foreach", "fused") or cfg.prefetch_factor < 1:
        raise ValueError("optimizer_impl must be auto/foreach/fused; prefetch_factor must be positive")
    if cfg.precision not in (("fp32", "bf16", "fp16") if isinstance(cfg, BertConfig) else ("fp32", "bf16")):
        raise ValueError("precision must be fp32/bf16, or fp16 for BERT")
    if (cfg.imagenet_backend or cfg.cuda_prefetch or cfg.imagenet_cache_validation
            or cfg.imagenet_randaugment != "auto" or cfg.imagenet_random_erasing != "auto"
            or cfg.imagenet_scratch_dir):
        from codeq.imagenet.options import validate_options
        validate_options(cfg)
    if min(cfg.epochs, cfg.batch_size, cfg.accum_steps) < 1 or cfg.workers < 0:
        raise ValueError("epochs, batch_size, accum_steps must be positive; workers must be nonnegative")
    if not 0 <= cfg.seed < 2**32 or not 2 <= cfg.min_bits <= cfg.max_bits <= 16 or not 2 <= cfg.w_bits <= 16:
        raise ValueError("Invalid seed or weight bit-width range")
    if any(bits not in range(1, 17) and bits != 32 for bits in (cfg.act_bits, cfg.input_act_bits)):
        raise ValueError("Activation bits must be 1–16 or 32")
    if cfg.act_quantizer not in ("minmax", "lsq"):
        raise ValueError("act_quantizer must be minmax or lsq")
    if cfg.act_signed not in ("auto", "signed", "unsigned"):
        raise ValueError("act_signed must be auto, signed, or unsigned")
    if cfg.act_quantizer == "lsq" and 1 in (cfg.act_bits, cfg.input_act_bits):
        raise ValueError("LSQ activation bits must be 2–16 or 32")


def config_key(cfg):
    return json.dumps({k: v for k, v in asdict(cfg).items() if k not in RUNTIME_FIELDS | {"seed"}}, sort_keys=True)
