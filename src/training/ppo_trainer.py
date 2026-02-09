"""PPO trainer with DeepSpeed Hybrid Engine — Steps 3-6 of the RLHF pipeline.

Implements the core RLHF loop:
  1. Initialize actor with DeepSpeed Hybrid Engine (``hybrid_engine.enabled=true``).
  2. Generate experience: ``model.eval()`` → ``model.generate()``
  3. Compute rewards and advantages.
  4. PPO policy update: ``model.train()`` → ``engine.backward()`` → ``engine.step()``
  5. Repeat and checkpoint.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import deepspeed
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import load_prompt_data
from src.models.actor import ActorModel
from src.models.critic import CriticModel
from src.models.reward import RewardModel
from src.utils.helpers import gather_log_probs, get_all_reduce_mean, print_rank_0, set_seed

logger = logging.getLogger(__name__)


class PPOTrainer:
    """Proximal Policy Optimization trainer using DeepSpeed Hybrid Engine.

    The actor model is wrapped in a ``DeepSpeedHybridEngine`` which provides
    inference-optimized generation (fused kernels, LoRA fusion) during
    ``model.eval()`` and gradient-enabled training during ``model.train()``.

    Args:
        config: Full pipeline configuration dictionary.
        actor: Actor model instance (will be wrapped in Hybrid Engine).
        critic: Critic model instance.
        reward_model: Frozen reward model for scoring generated responses.
        ref_model: Frozen reference model for KL divergence computation.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        actor: ActorModel,
        critic: CriticModel,
        reward_model: RewardModel,
        ref_model: Optional[ActorModel] = None,
    ) -> None:
        self.config = config
        self.ppo_cfg = config["ppo"]
        self.model_cfg = config["model"]
        self.data_cfg = config["data"]

        # PPO hyperparameters
        self.kl_coeff = self.ppo_cfg.get("kl_coeff", 0.1)
        self.clip_range = self.ppo_cfg.get("clip_range", 0.2)
        self.value_loss_coeff = self.ppo_cfg.get("value_loss_coeff", 0.5)
        self.gamma = self.ppo_cfg.get("gamma", 1.0)
        self.lam = self.ppo_cfg.get("lam", 0.95)
        self.max_grad_norm = self.ppo_cfg.get("max_grad_norm", 1.0)
        self.ppo_epochs = self.ppo_cfg.get("ppo_epochs", 4)

        self.reward_model = reward_model
        self.ref_model = ref_model

        # ---- Step 3: Hybrid Engine Initialization ----
        print_rank_0("Step 3: Initializing DeepSpeed Hybrid Engine for actor...")
        actor_ds_config = self._resolve_actor_ds_config()
        self.actor_engine, self.actor_optimizer, _, _ = deepspeed.initialize(
            model=actor.model,
            model_parameters=[p for p in actor.model.parameters() if p.requires_grad],
            config=actor_ds_config,
        )
        self.tokenizer = actor.tokenizer
        print_rank_0(
            f"Step 3: Actor engine type: {type(self.actor_engine).__name__} "
            f"(hybrid_engine.enabled={actor_ds_config.get('hybrid_engine', {}).get('enabled', False)})"
        )

        # Initialize critic with standard DeepSpeed engine
        print_rank_0("Step 3: Initializing DeepSpeed engine for critic...")
        critic_ds_config = self._resolve_critic_ds_config()
        self.critic_engine, self.critic_optimizer, _, _ = deepspeed.initialize(
            model=critic,
            model_parameters=critic.parameters(),
            config=critic_ds_config,
        )

        print_rank_0("Step 3: Hybrid Engine initialization complete.")

    def train(self) -> str:
        """Run the full PPO training loop (Steps 4-6).

        Returns:
            Path to the final checkpoint directory.
        """
        set_seed(self.config.get("seed", 42))

        # Load prompt data
        prompt_dataset = load_prompt_data(
            dataset_name=self.data_cfg["prompt_dataset"],
            tokenizer=self.tokenizer,
            max_length=self.model_cfg.get("max_length", 256),
            max_samples=self.data_cfg.get("max_samples"),
        )
        prompt_dataloader = DataLoader(
            prompt_dataset,
            batch_size=self.ppo_cfg["experience_batch_size"],
            shuffle=True,
            drop_last=True,
        )

        output_dir = self.ppo_cfg["output_dir"]
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        num_episodes = self.ppo_cfg["num_episodes"]
        save_interval = self.ppo_cfg.get("save_interval", 10)
        log_interval = self.ppo_cfg.get("log_interval", 1)

        print_rank_0(f"Steps 4-6: Starting PPO training for {num_episodes} episode(s)...")
        prompt_iter = iter(prompt_dataloader)

        for episode in range(1, num_episodes + 1):
            # Reload iterator if exhausted
            try:
                prompt_batch = next(prompt_iter)
            except StopIteration:
                prompt_iter = iter(prompt_dataloader)
                prompt_batch = next(prompt_iter)

            prompt_ids = prompt_batch["input_ids"].to(self.actor_engine.device)
            prompt_mask = prompt_batch["attention_mask"].to(self.actor_engine.device)

            # ---- Step 4: Experience Generation ----
            experience = self._generate_experience(prompt_ids, prompt_mask)

            # ---- Step 5: PPO Policy Update ----
            ppo_stats = self._ppo_update(experience)

            # Logging
            if episode % log_interval == 0:
                reward_mean = experience["rewards"].mean().item()
                print_rank_0(
                    f"Episode {episode}/{num_episodes} | "
                    f"reward={reward_mean:.4f} | "
                    f"policy_loss={ppo_stats['policy_loss']:.4f} | "
                    f"value_loss={ppo_stats['value_loss']:.4f} | "
                    f"kl={ppo_stats['kl_div']:.4f}"
                )

            # ---- Step 6: Checkpoint ----
            if episode % save_interval == 0:
                tag = f"episode_{episode}"
                print_rank_0(f"Step 6: Saving checkpoint at episode {episode}...")
                self.actor_engine.save_checkpoint(output_dir, tag=tag)
                self.critic_engine.save_checkpoint(
                    output_dir, tag=f"critic_{tag}"
                )

        # Final save
        print_rank_0("Step 6: Saving final checkpoint...")
        self.actor_engine.save_checkpoint(output_dir, tag="final")
        self.critic_engine.save_checkpoint(output_dir, tag="critic_final")

        print_rank_0("Steps 4-6: PPO training complete.")
        return output_dir

    @torch.no_grad()
    def _generate_experience(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Generate responses and compute rewards (Step 4).

        Switches the Hybrid Engine to eval mode for optimized inference,
        generates responses, computes rewards and values, then returns
        the experience batch.

        Args:
            prompt_ids: Prompt token IDs (batch, prompt_len).
            prompt_mask: Prompt attention mask (batch, prompt_len).

        Returns:
            Dictionary containing input_ids, attention_mask, rewards, values,
            old_log_probs, and response start position.
        """
        max_gen = self.model_cfg.get("max_gen_length", 256)

        # Switch to inference mode — Hybrid Engine applies optimized kernels
        self.actor_engine.eval()

        # Generate responses
        gen_ids = self.actor_engine.module.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            max_new_tokens=max_gen,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Build full sequence attention mask
        gen_mask = (gen_ids != self.tokenizer.pad_token_id).long()
        prompt_len = prompt_ids.shape[1]

        # Compute actor log probs on generated sequences
        self.actor_engine.eval()
        actor_out = self.actor_engine(input_ids=gen_ids, attention_mask=gen_mask)
        actor_log_probs = gather_log_probs(actor_out.logits[:, :-1, :], gen_ids[:, 1:])

        # Compute reference log probs for KL divergence
        if self.ref_model is not None:
            self.ref_model.eval()
            ref_out = self.ref_model(input_ids=gen_ids, attention_mask=gen_mask)
            ref_log_probs = gather_log_probs(ref_out.logits[:, :-1, :], gen_ids[:, 1:])
        else:
            ref_log_probs = actor_log_probs.detach().clone()

        # Compute rewards from the reward model
        rewards = self.reward_model(input_ids=gen_ids, attention_mask=gen_mask)

        # Compute value estimates from the critic
        self.critic_engine.eval()
        values = self.critic_engine(input_ids=gen_ids, attention_mask=gen_mask)

        return {
            "input_ids": gen_ids,
            "attention_mask": gen_mask,
            "rewards": rewards,
            "values": values,
            "old_log_probs": actor_log_probs,
            "ref_log_probs": ref_log_probs,
            "prompt_len": prompt_len,
        }

    def _ppo_update(self, experience: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform PPO updates on the actor and critic (Step 5).

        Switches the Hybrid Engine back to training mode, computes advantages
        via GAE, and runs multiple PPO epochs of minibatch updates.

        Args:
            experience: Dictionary from ``_generate_experience``.

        Returns:
            Dictionary of aggregated training statistics.
        """
        input_ids = experience["input_ids"]
        attention_mask = experience["attention_mask"]
        old_log_probs = experience["old_log_probs"]
        ref_log_probs = experience["ref_log_probs"]
        rewards = experience["rewards"]
        old_values = experience["values"]
        prompt_len = experience["prompt_len"]

        # Compute per-token KL penalty
        kl_penalty = self.kl_coeff * (old_log_probs - ref_log_probs)

        # Distribute reward to last token and subtract KL penalty
        seq_len = old_log_probs.shape[1]
        token_rewards = -kl_penalty.clone()
        # Add the scalar reward at the last non-padding position
        response_mask = attention_mask[:, 1:].float()  # shift for log_prob alignment
        last_positions = response_mask.sum(dim=1).long() - 1
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        token_rewards[batch_indices, last_positions.clamp(min=0)] += rewards

        # GAE advantage estimation
        advantages, returns = self._compute_gae(
            token_rewards, old_values[:, :-1], response_mask
        )

        # Switch to training mode — Hybrid Engine restores gradient computation
        self.actor_engine.train()
        self.critic_engine.train()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_kl = 0.0
        num_updates = 0

        mini_batch_size = self.ppo_cfg.get("mini_batch_size", 16)
        batch_size = input_ids.size(0)

        for ppo_epoch in range(self.ppo_epochs):
            indices = torch.randperm(batch_size, device=input_ids.device)
            for start in range(0, batch_size, mini_batch_size):
                end = min(start + mini_batch_size, batch_size)
                mb_idx = indices[start:end]

                mb_ids = input_ids[mb_idx]
                mb_mask = attention_mask[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_advantages = advantages[mb_idx]
                mb_returns = returns[mb_idx]

                # Actor forward
                actor_out = self.actor_engine(input_ids=mb_ids, attention_mask=mb_mask)
                new_log_probs = gather_log_probs(actor_out.logits[:, :-1, :], mb_ids[:, 1:])

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - mb_old_lp)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Actor backward + step
                self.actor_engine.backward(policy_loss)
                self.actor_engine.step()

                # Critic forward
                new_values = self.critic_engine(input_ids=mb_ids, attention_mask=mb_mask)
                value_loss = F.mse_loss(new_values[:, :-1], mb_returns)
                scaled_value_loss = self.value_loss_coeff * value_loss

                # Critic backward + step
                self.critic_engine.backward(scaled_value_loss)
                self.critic_engine.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_kl += (mb_old_lp - new_log_probs).mean().item()
                num_updates += 1

        return {
            "policy_loss": total_policy_loss / max(num_updates, 1),
            "value_loss": total_value_loss / max(num_updates, 1),
            "kl_div": total_kl / max(num_updates, 1),
        }

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation (GAE).

        Args:
            rewards: Per-token rewards of shape (batch, seq_len).
            values: Per-token value estimates of shape (batch, seq_len).
            mask: Response mask of shape (batch, seq_len).

        Returns:
            Tuple of (advantages, returns), each of shape (batch, seq_len).
        """
        seq_len = rewards.shape[1]
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(rewards.size(0), device=rewards.device)

        for t in reversed(range(seq_len)):
            if t == seq_len - 1:
                next_value = torch.zeros(rewards.size(0), device=rewards.device)
            else:
                next_value = values[:, t + 1]
            delta = rewards[:, t] + self.gamma * next_value * mask[:, t] - values[:, t]
            last_gae = delta + self.gamma * self.lam * mask[:, t] * last_gae
            advantages[:, t] = last_gae

        returns = advantages + values
        # Normalize advantages
        adv_mean = (advantages * mask).sum() / mask.sum().clamp(min=1)
        adv_std = ((advantages - adv_mean).pow(2) * mask).sum() / mask.sum().clamp(min=1)
        advantages = (advantages - adv_mean) / (adv_std.sqrt() + 1e-8)

        return advantages, returns

    def _resolve_actor_ds_config(self) -> Dict[str, Any]:
        """Replace 'auto' placeholders in the actor DeepSpeed config."""
        ds = dict(self.ppo_cfg["actor_deepspeed"])
        bs = self.ppo_cfg.get("mini_batch_size", 16)
        gas = 1
        lr = self.ppo_cfg["learning_rate"]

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
        return ds

    def _resolve_critic_ds_config(self) -> Dict[str, Any]:
        """Replace 'auto' placeholders in the critic DeepSpeed config."""
        ds = dict(self.ppo_cfg["critic_deepspeed"])
        bs = self.ppo_cfg.get("mini_batch_size", 16)
        gas = 1
        lr = self.ppo_cfg["learning_rate"]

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
        return ds
