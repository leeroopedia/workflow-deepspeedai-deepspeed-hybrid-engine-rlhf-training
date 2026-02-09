#!/usr/bin/env python3
"""Run only the Reward Model training phase.

Usage:
    python scripts/run_reward.py --config config/default.yaml
    deepspeed --num_gpus=4 scripts/run_reward.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.reward_trainer import RewardTrainer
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

    trainer = RewardTrainer(config)
    output_dir = trainer.train()
    print_rank_0(f"Reward model checkpoint saved to: {output_dir}")


if __name__ == "__main__":
    main()
