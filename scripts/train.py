#!/usr/bin/env python3
"""Full RLHF training pipeline using DeepSpeed Hybrid Engine.

Runs all six steps sequentially:
  1. Supervised Fine-Tuning (SFT)
  2. Reward Model Training
  3. Hybrid Engine Initialization
  4. Experience Generation
  5. PPO Policy Update
  6. Iteration and Checkpoint

Usage:
    # Single GPU
    python scripts/train.py --config config/default.yaml

    # Multi-GPU with DeepSpeed launcher
    deepspeed --num_gpus=4 scripts/train.py --config config/default.yaml

    # With experiment override
    python scripts/train.py --config config/default.yaml \\
        --experiment config/experiments/opt350m_debug.yaml

    # Skip SFT and reward model training (use existing checkpoints)
    python scripts/train.py --config config/default.yaml \\
        --skip-sft --sft-checkpoint checkpoints/sft \\
        --skip-reward --reward-checkpoint checkpoints/reward
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.actor import ActorModel
from src.models.critic import CriticModel
from src.models.reward import RewardModel
from src.training.ppo_trainer import PPOTrainer
from src.training.reward_trainer import RewardTrainer
from src.training.sft_trainer import SFTTrainer
from src.utils.config import load_config
from src.utils.helpers import print_rank_0, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to base configuration YAML file.",
    )
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Path to experiment config that overrides base values.",
    )
    parser.add_argument(
        "--skip-sft", action="store_true",
        help="Skip SFT training and use an existing checkpoint.",
    )
    parser.add_argument(
        "--sft-checkpoint", type=str, default=None,
        help="Path to existing SFT checkpoint (required with --skip-sft).",
    )
    parser.add_argument(
        "--skip-reward", action="store_true",
        help="Skip reward model training and use an existing checkpoint.",
    )
    parser.add_argument(
        "--reward-checkpoint", type=str, default=None,
        help="Path to existing reward model checkpoint (required with --skip-reward).",
    )
    parser.add_argument(
        "--local_rank", type=int, default=-1,
        help="Local rank for distributed training (set by DeepSpeed launcher).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, experiment_path=args.experiment)

    set_seed(config.get("seed", 42))
    print_rank_0("=" * 60)
    print_rank_0("DeepSpeed Hybrid Engine RLHF Training Pipeline")
    print_rank_0("=" * 60)

    # ---- Step 1: Supervised Fine-Tuning ----
    if args.skip_sft:
        if args.sft_checkpoint is None:
            raise ValueError("--sft-checkpoint is required when using --skip-sft")
        sft_output = args.sft_checkpoint
        print_rank_0(f"Skipping SFT, using checkpoint: {sft_output}")
    else:
        sft_trainer = SFTTrainer(config)
        sft_output = sft_trainer.train()

    # ---- Step 2: Reward Model Training ----
    if args.skip_reward:
        if args.reward_checkpoint is None:
            raise ValueError("--reward-checkpoint is required when using --skip-reward")
        rm_output = args.reward_checkpoint
        print_rank_0(f"Skipping reward model, using checkpoint: {rm_output}")
    else:
        rm_trainer = RewardTrainer(config)
        rm_output = rm_trainer.train()

    # ---- Steps 3-6: PPO with Hybrid Engine ----
    print_rank_0("Initializing models for PPO...")

    # Actor model (with optional LoRA)
    actor = ActorModel.from_config(config)

    # Critic model
    critic = CriticModel.from_config(config)

    # Reward model (frozen)
    reward_model = RewardModel.from_config(config)
    reward_model.eval()
    for param in reward_model.parameters():
        param.requires_grad = False

    # Reference model (frozen copy of actor for KL divergence)
    ref_model = ActorModel.from_config(
        {**config, "model": {**config["model"], "use_lora": False}}
    )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    ppo_trainer = PPOTrainer(
        config=config,
        actor=actor,
        critic=critic,
        reward_model=reward_model,
        ref_model=ref_model,
    )
    ppo_output = ppo_trainer.train()

    print_rank_0("=" * 60)
    print_rank_0(f"RLHF training complete. Final checkpoint: {ppo_output}")
    print_rank_0("=" * 60)


if __name__ == "__main__":
    main()
