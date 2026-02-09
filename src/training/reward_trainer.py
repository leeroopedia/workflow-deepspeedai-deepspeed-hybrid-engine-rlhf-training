"""Reward model trainer — Step 2 of the RLHF pipeline.

Trains a reward model on human preference data (chosen vs. rejected pairs)
using a pairwise ranking loss with DeepSpeed ZeRO optimization.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import deepspeed
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import load_preference_data
from src.models.reward import RewardModel
from src.utils.helpers import print_rank_0, set_seed

logger = logging.getLogger(__name__)


class RewardTrainer:
    """Trainer for the reward model phase of RLHF.

    Wraps a RewardModel in a DeepSpeedEngine and trains it on preference pairs
    using a pairwise ranking loss (Bradley-Terry model).

    Args:
        config: Full pipeline configuration dictionary.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.model_cfg = config["model"]
        self.rm_cfg = config["reward"]
        self.data_cfg = config["data"]

    def train(self) -> str:
        """Run reward model training and return the checkpoint path.

        Returns:
            Output directory containing the reward model checkpoint.
        """
        set_seed(self.config.get("seed", 42))

        # Load reward model
        print_rank_0("Step 2: Initializing reward model...")
        reward_model = RewardModel(
            model_name_or_path=self.model_cfg["name_or_path"],
            tokenizer_name_or_path=self.model_cfg.get("tokenizer_name_or_path"),
        )
        tokenizer = reward_model.tokenizer

        # Load preference dataset
        print_rank_0("Step 2: Loading preference dataset...")
        dataset = load_preference_data(
            dataset_name=self.data_cfg["reward_dataset"],
            tokenizer=tokenizer,
            max_length=self.model_cfg.get("max_length", 512),
            max_samples=self.data_cfg.get("max_samples"),
        )

        # Resolve DeepSpeed config
        ds_config = self._resolve_ds_config()

        # Initialize DeepSpeed engine
        print_rank_0("Step 2: Initializing DeepSpeed engine for reward model...")
        engine, optimizer, _, _ = deepspeed.initialize(
            model=reward_model,
            model_parameters=reward_model.parameters(),
            config=ds_config,
        )

        # DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=self.rm_cfg["per_device_batch_size"],
            shuffle=True,
            num_workers=self.data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        # Scheduler
        total_steps = len(dataloader) * self.rm_cfg["num_epochs"]
        warmup_steps = int(total_steps * self.rm_cfg.get("warmup_ratio", 0.1))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        # Training loop
        print_rank_0(f"Step 2: Starting reward model training for {self.rm_cfg['num_epochs']} epoch(s)...")
        engine.train()
        global_step = 0
        for epoch in range(self.rm_cfg["num_epochs"]):
            epoch_loss = 0.0
            correct = 0
            total = 0
            progress = tqdm(dataloader, desc=f"RM Epoch {epoch + 1}", disable=not _is_rank_0())
            for batch in progress:
                batch = {k: v.to(engine.device) for k, v in batch.items()}

                loss = engine.module.compute_loss(
                    chosen_ids=batch["chosen_input_ids"],
                    chosen_mask=batch["chosen_attention_mask"],
                    rejected_ids=batch["rejected_input_ids"],
                    rejected_mask=batch["rejected_attention_mask"],
                )

                engine.backward(loss)
                engine.step()
                scheduler.step()

                # Track accuracy
                with torch.no_grad():
                    chosen_r = engine.module.forward(
                        batch["chosen_input_ids"], batch["chosen_attention_mask"]
                    )
                    rejected_r = engine.module.forward(
                        batch["rejected_input_ids"], batch["rejected_attention_mask"]
                    )
                    correct += (chosen_r > rejected_r).sum().item()
                    total += chosen_r.size(0)

                epoch_loss += loss.item()
                global_step += 1
                progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / max(total, 1):.2%}")

            avg_loss = epoch_loss / len(dataloader)
            accuracy = correct / max(total, 1)
            print_rank_0(
                f"Step 2: RM Epoch {epoch + 1} — avg loss: {avg_loss:.4f}, accuracy: {accuracy:.2%}"
            )

        # Save checkpoint
        output_dir = self.rm_cfg["output_dir"]
        print_rank_0(f"Step 2: Saving reward model checkpoint to {output_dir}")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        engine.save_checkpoint(output_dir, tag="final")
        tokenizer.save_pretrained(output_dir)

        print_rank_0("Step 2: Reward model training complete.")
        return output_dir

    def _resolve_ds_config(self) -> Dict[str, Any]:
        """Replace 'auto' placeholders in the DeepSpeed config with actual values."""
        ds = dict(self.rm_cfg["deepspeed"])
        bs = self.rm_cfg["per_device_batch_size"]
        gas = self.rm_cfg["gradient_accumulation_steps"]
        lr = self.rm_cfg["learning_rate"]
        wd = self.rm_cfg.get("weight_decay", 0.0)

        if ds.get("train_micro_batch_size_per_gpu") == "auto":
            ds["train_micro_batch_size_per_gpu"] = bs
        if ds.get("gradient_accumulation_steps") == "auto":
            ds["gradient_accumulation_steps"] = gas
        if ds.get("train_batch_size") == "auto":
            ds["train_batch_size"] = bs * gas

        opt = ds.get("optimizer", {})
        params = opt.get("params", {})
        if params.get("lr") == "auto":
            params["lr"] = lr
        if params.get("weight_decay") == "auto":
            params["weight_decay"] = wd
        return ds


def _is_rank_0() -> bool:
    import torch.distributed as dist
    return not dist.is_initialized() or dist.get_rank() == 0
