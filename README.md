# CoDeQ

Compression with a Dead-Zone Quantizer for differentiable joint pruning and quantization. This repository contains the paper's fixed 4-bit (W4) and mixed-precision (MP) training recipes, ablations, and CUDA matrix benchmarks. [Paper](https://arxiv.org/abs/2512.12981)

## Get started

Use Python 3.10+, `uv`, and an NVIDIA GPU for training.

```bash
git clone https://github.com/saintslab/CoDeQ.git
cd CoDeQ
uv sync --locked
uv run --locked python sweep.py run --config configs/selected/resnet20_cifar10_mp.json
```

This downloads CIFAR-10 into `data/` and runs the three saved ResNet-20 MP seeds. Add `--dry-run` to preview a run or `--out_dir` to choose its output directory.

## Quickstart

Apply CoDeQ to any PyTorch model with `nn.Conv2d` or `nn.Linear` layers:

```python
from functools import partial
import torch
from codeq.config import Config
from codeq.quantization import attach, param_groups, project_thetas
from codeq.resource_cost import SparseBOPCost
from codeq.utils.metrics import measure, tracker

cfg = Config(
    lr=1e-3,
    weight_decay=1e-4,
    learn_bits=True,                 # False for fixed-bit (e.g. w_bits=4, bit_backward="ste")
    min_bits=2,
    max_bits=8,
    bit_backward="adjacent",
    dz_lr=5e-5,
    bit_lr=5e-5,
    bop_cost_lambda=10.0,
    bop_cost_density="retained_span",
)

model = ...  # any nn.Module with Conv2d / Linear layers

# Attach CoDeQ weight (and optional activation) quantizers
attach(model, cfg)

# Separate model and quantizer parameter groups (theta_dz, theta_bit),
# and project thetas back to valid bounds after each optimizer step
optimizer = torch.optim.AdamW(param_groups(model, cfg))
optimizer.register_step_post_hook(
    partial(project_thetas, min_theta_bit=cfg.min_bits / cfg.max_bits)
)

# Joint BOP compression penalty and metrics tracker
model.eval()
bop_tracker = tracker(model, example_inputs)
bop_cost = SparseBOPCost(bop_tracker, cfg)

model.train()
for x, y in train_loader:
    loss = criterion(model(x), y) + cfg.bop_cost_lambda * bop_cost()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

model.eval()
stats = measure(model, bop_tracker)  # bops (%), sparsity (%), mean_bits
```

`attach(model, cfg)` parametrizes every `nn.Conv2d` and `nn.Linear` layer with `DeadZoneQuantizer` (set `act_bits < 32` to also quantize activations). During evaluation, wrap inference in `with torch.nn.utils.parametrize.cached():` to reuse quantized weights across batches.

## Paper experiments

[Saved recipes](configs/selected/) cover ResNet-20, VGG7, SimpleViT, DeiT-Tiny, ViT-Small, and BERT in W4 and MP modes. [Ablation recipes](configs/ablations/) cover compression pressure, precision gradients, and pruning followed by uniform quantization. Each JSON stores the training settings and replication seeds.

Pass any recipe to `sweep.py run --config`. The [model plans](sweeps/main/) run both weight modes with their saved seeds:

```bash
uv run --locked python sweep.py run sweeps/main/resnet20_cifar10.json
```

### ImageNet-1K

DeiT-Tiny and ViT-Small use pretrained weights, DALI, and BF16 training on Linux with a BF16-capable NVIDIA GPU. Set `IMAGENET_ROOT` to an extracted dataset with matching `train/<class>` and `val/<class>` directories.

```bash
uv sync --locked --extra imagenet
uv run --locked --extra imagenet python sweep.py run sweeps/main/vit_small_imagenet.json --data_dir "$IMAGENET_ROOT"
```

Use [the DeiT-Tiny plan](sweeps/main/deit_tiny_imagenet.json) to reproduce that model instead.

### BERT on SQuAD 1.1

BERT also requires a BF16-capable NVIDIA GPU. The plan downloads the pinned BERT-base-uncased weights, tokenizer, and SQuAD 1.1 data, then runs three seeds for each weight mode.

```bash
uv sync --locked --extra llm
uv run --locked --extra llm python sweep.py run sweeps/main/bert_base_squad.json
```

### Runs and checkpoints

Each attempt writes its resolved config, epoch history, final-epoch results in `summary.json`, and checkpoints to `runs/<recipe>/seed_<seed>_<run_id>/`. Reported results use final-epoch means and sample standard deviations across seeds; CIFAR-10 uses the official test split.

For one seed, use `train.py --config ...` for vision or `python -m llm --config ...` for BERT. Both default to the first saved seed and accept `--seed`. Set `RUN_DIR` to an interrupted run's directory to resume from `last.pt`, restoring training and RNG state:

```bash
uv run --locked python train.py --resume "$RUN_DIR"
uv run --locked --extra llm python -m llm --resume "$RUN_DIR"
```

`best.pt` is for evaluation.

## CUDA matrix benchmarks

The paper suite uses an A100-SXM4-40GB with eight input rows, four projection shapes, and six target sparsities. Build on Linux with CUDA 12.8, `nvcc`, cuBLASLt, and cuSPARSE.

```bash
make -C benchmarks/matmul CUDA_ARCH=80
uv run --locked pytest tests/test_matmul_gpu.py
uv run --locked python -m benchmarks.matmul.run --suite benchmarks/matmul/suites/paper_t8.json
```

Set `MATMUL_RUN` to the run directory printed by the benchmark, then summarize its measurements:

```bash
uv run --locked python -m benchmarks.matmul.summarize "$MATMUL_RUN"
```

See the [source manifest](benchmarks/matmul/sources.json) for upstream revisions and adaptations, and the [vendor directory](benchmarks/matmul/native/vendor/) for licenses.

## Tests

```bash
uv run --locked --extra llm pytest
```

Tests use synthetic inputs and local tokenizers. DALI and native kernel checks require CUDA and their corresponding dependencies.
