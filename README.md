# DeepSpeed Hybrid Engine RLHF Training

> End-to-end Reinforcement Learning from Human Feedback (RLHF) pipeline using DeepSpeed's Hybrid Engine for efficient inference-training switching.

## Overview

### What is this?

This project implements a complete RLHF training pipeline that aligns language models with human preferences. It uses DeepSpeed's Hybrid Engine, which allows a single model to seamlessly switch between fast inference mode (for generating responses) and full training mode (for updating the model with PPO), eliminating the need for separate inference and training setups.

### Why use this?

RLHF training requires alternating between two very different workloads: generating text (inference) and updating model weights (training). Without the Hybrid Engine, you would need to maintain separate model copies or accept slow generation during the training loop. The Hybrid Engine applies inference-time kernel optimizations (fused attention, kernel injection) during generation and automatically reverts to gradient-enabled mode for PPO updates — giving you the best of both worlds in a single process.

### When to use this?

Use this workflow when you need to:

- Fine-tune a language model to follow instructions and align with human preferences
- Build a ChatGPT-style assistant using PPO-based RLHF
- Combine parameter-efficient fine-tuning (LoRA) with RLHF
- Scale RLHF training across multiple GPUs with ZeRO memory optimization

**Example use cases:**

- Training a conversational AI assistant from a base language model
- Aligning a code generation model with human quality judgments
- Building a content moderation model that scores responses by safety

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.7+ with compatible NVIDIA GPU(s)
- At least 24 GB GPU memory for OPT-1.3B (or 8 GB for OPT-350M debug config)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-deepspeedai-deepspeed-hybrid-engine-rlhf-training.git
cd workflow-deepspeedai-deepspeed-hybrid-engine-rlhf-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline (SFT → Reward → PPO) on a single GPU
python scripts/train.py --config config/default.yaml

# Quick debug run with a small model
python scripts/train.py --config config/default.yaml \
    --experiment config/experiments/opt350m_debug.yaml

# Multi-GPU with DeepSpeed launcher
deepspeed --num_gpus=4 scripts/train.py --config config/default.yaml
```

---

## Project Structure

```
workflow-deepspeedai-deepspeed-hybrid-engine-rlhf-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Base configuration for all phases
│   └── experiments/
│       └── opt350m_debug.yaml      # Small-model debug config
├── src/
│   ├── data/
│   │   └── dataset.py              # SFT, Preference, and Prompt datasets
│   ├── models/
│   │   ├── actor.py                # Actor (policy) model with LoRA support
│   │   ├── critic.py               # Critic (value) model
│   │   └── reward.py               # Reward model with pairwise ranking loss
│   ├── training/
│   │   ├── sft_trainer.py          # Step 1: Supervised Fine-Tuning
│   │   ├── reward_trainer.py       # Step 2: Reward Model Training
│   │   └── ppo_trainer.py          # Steps 3-6: PPO with Hybrid Engine
│   └── utils/
│       ├── config.py               # YAML config loading with overrides
│       └── helpers.py              # Seed, logging, distributed utilities
├── scripts/
│   ├── train.py                    # Full pipeline entry point
│   ├── run_sft.py                  # SFT-only entry point
│   ├── run_reward.py               # Reward model-only entry point
│   └── run_ppo.py                  # PPO-only entry point
└── tests/
    ├── test_config.py              # Config loading tests
    └── test_data.py                # Dataset class tests
```

**Why this structure?** RLHF involves three distinct training phases (SFT, reward, PPO), three different model types (actor, critic, reward), and specialized datasets for each phase. The structure mirrors these separations so each concern can be developed and tested independently. The `scripts/` directory provides both a unified entry point and phase-specific scripts for iterative development.

---

## Configuration

All settings live in YAML files under `config/`. The system supports hierarchical overrides:

```
default.yaml → experiments/opt350m_debug.yaml → CLI overrides
```

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `model.name_or_path` | Base model identifier | HuggingFace model name or local path | `facebook/opt-1.3b` |
| `model.use_lora` | Enable LoRA adapters | Parameter-efficient training for the actor | `true` |
| `model.lora_rank` | LoRA rank | Dimension of low-rank matrices | `16` |
| `ppo.num_episodes` | PPO episodes | Number of generate-then-train iterations | `100` |
| `ppo.ppo_epochs` | PPO epochs per episode | Mini-batch update passes per experience batch | `4` |
| `ppo.kl_coeff` | KL penalty coefficient | Prevents policy from diverging from reference | `0.1` |
| `ppo.clip_range` | PPO clip range | Clipped surrogate objective range | `0.2` |
| `ppo.actor_deepspeed.hybrid_engine.enabled` | Enable Hybrid Engine | Activates inference optimizations during generation | `true` |
| `ppo.actor_deepspeed.hybrid_engine.max_out_tokens` | Max generation tokens | Token budget for Hybrid Engine inference | `512` |
| `ppo.actor_deepspeed.hybrid_engine.pin_parameters` | Pin parameters | Keep parameters in memory for faster mode switching | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The RLHF pipeline runs six steps, grouped into three phases:

#### Phase 1: Supervised Fine-Tuning (Step 1)

Trains the base model on instruction-response pairs using standard causal language modeling.

```bash
python scripts/run_sft.py --config config/default.yaml
```

The SFT checkpoint becomes the starting point for both the actor and reference models.

#### Phase 2: Reward Model Training (Step 2)

Trains a scalar reward model on human preference pairs (chosen vs. rejected responses).

```bash
python scripts/run_reward.py --config config/default.yaml
```

#### Phase 3: PPO with Hybrid Engine (Steps 3-6)

Initializes the actor with DeepSpeed's Hybrid Engine and runs the PPO loop:

1. **Step 3 — Initialization**: `deepspeed.initialize()` with `hybrid_engine.enabled=true` creates a `DeepSpeedHybridEngine` that wraps the actor model.
2. **Step 4 — Generation**: `model.eval()` activates inference kernels; `model.generate()` produces responses.
3. **Step 5 — PPO Update**: `model.train()` restores gradient computation; `engine.backward()` and `engine.step()` update the policy.
4. **Step 6 — Iteration**: Repeat steps 4-5 and save checkpoints periodically.

```bash
python scripts/run_ppo.py --config config/default.yaml
```

Or run everything together:

```bash
python scripts/train.py --config config/default.yaml
```

### Advanced Options

**Skip phases with existing checkpoints:**

```bash
python scripts/train.py --config config/default.yaml \
    --skip-sft --sft-checkpoint checkpoints/sft \
    --skip-reward --reward-checkpoint checkpoints/reward
```

**ZeRO Stage 3 for larger models:** Update the DeepSpeed config section in `default.yaml`:

```yaml
ppo:
  actor_deepspeed:
    zero_optimization:
      stage: 3
      offload_optimizer:
        device: "cpu"
```

**Disable LoRA for full fine-tuning:**

```yaml
model:
  use_lora: false
```

---

## How the Hybrid Engine Works

The key innovation is the `DeepSpeedHybridEngine`, which extends `DeepSpeedEngine` with:

1. **`model.eval()`** — Replaces transformer layer forward methods with inference-optimized containers (fused kernels, optimized attention). If LoRA is active, LoRA weights are fused into the base model for faster inference.

2. **`model.generate()`** — Runs text generation using the optimized inference path. The Hybrid Engine handles LoRA fusion/unfusion automatically.

3. **`model.train()`** — Restores original forward methods and unfuses LoRA weights, enabling gradient computation for PPO updates.

This approach gives you inference-speed generation and training-grade gradient computation in a single engine, which is critical for RLHF where the majority of compute goes to experience generation.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures.

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [DeepSpeed GitHub Repository](https://github.com/deepspeedai/DeepSpeed)
- [DeepSpeed-Chat: RLHF Training Blog](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/deepspeed-chat/README.md)
- [DeepSpeed-Chat Paper (arXiv:2308.01320)](https://arxiv.org/abs/2308.01320)
- [DeepSpeed Documentation](https://www.deepspeed.ai)
- [Hybrid Engine source: `deepspeed/runtime/hybrid_engine.py`](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/hybrid_engine.py)

---

## License

This project is provided under the Apache License 2.0, consistent with the DeepSpeed project.
