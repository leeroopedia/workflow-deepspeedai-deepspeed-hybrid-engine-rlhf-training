#!/usr/bin/env python3
"""Run only the PPO phase with DeepSpeed Hybrid Engine.

Requires pre-trained SFT and reward model checkpoints.

Usage:
    python scripts/run_ppo.py --config config/default.yaml
    deepspeed --num_gpus=4 scripts/run_ppo.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.actor import ActorModel
from src.models.critic import CriticModel
from src.models.reward import RewardModel
from src.training.ppo_trainer import PPOTrainer
from src.utils.config import load_config
from src.utils.helpers import print_rank_0, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    config = load_config(args.config, experiment_path=args.experiment)
    set_seed(config.get("seed", 42))

    print_rank_0("Loading models for PPO...")
    actor = ActorModel.from_config(config)
    critic = CriticModel.from_config(config)

    reward_model = RewardModel.from_config(config)
    reward_model.eval()
    for param in reward_model.parameters():
        param.requires_grad = False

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
    output_dir = ppo_trainer.train()
    print_rank_0(f"PPO checkpoint saved to: {output_dir}")


if __name__ == "__main__":
    main()
