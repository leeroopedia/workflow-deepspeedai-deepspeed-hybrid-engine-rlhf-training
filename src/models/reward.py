"""Reward model for scoring generated responses.

The reward model is trained on human preference data (chosen vs. rejected pairs)
and produces a scalar score indicating response quality.
"""

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class RewardModel(nn.Module):
    """Scalar reward model built on a causal LM backbone.

    The LM head is replaced with a linear projection to a single scalar value.
    Trained with a pairwise ranking loss: score(chosen) > score(rejected).

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        tokenizer_name_or_path: Tokenizer identifier. Defaults to the model path.
        dtype: Model precision.
    """

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_name_or_path: Optional[str] = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        logger.info("Loading reward model from %s", model_name_or_path)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path or model_name_or_path
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        hidden_size = self.backbone.config.hidden_size
        self.reward_head = nn.Linear(hidden_size, 1, dtype=dtype)
        nn.init.zeros_(self.reward_head.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute a scalar reward for each sequence.

        Uses the hidden state at the last non-padding token position.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len).

        Returns:
            Reward scores of shape (batch,).
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )
        hidden_states = outputs.hidden_states[-1]
        # Use the last real token's representation for the reward score
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
        last_hidden = hidden_states[batch_indices, seq_lengths]
        rewards = self.reward_head(last_hidden).squeeze(-1)
        return rewards

    def compute_loss(
        self,
        chosen_ids: torch.Tensor,
        chosen_mask: torch.Tensor,
        rejected_ids: torch.Tensor,
        rejected_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pairwise ranking loss for reward model training.

        Trains the model so that chosen responses score higher than rejected ones.

        Args:
            chosen_ids: Token IDs for chosen responses.
            chosen_mask: Attention mask for chosen responses.
            rejected_ids: Token IDs for rejected responses.
            rejected_mask: Attention mask for rejected responses.

        Returns:
            Scalar loss tensor.
        """
        chosen_rewards = self.forward(chosen_ids, chosen_mask)
        rejected_rewards = self.forward(rejected_ids, rejected_mask)
        loss = -torch.log(torch.sigmoid(chosen_rewards - rejected_rewards)).mean()
        return loss

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "RewardModel":
        """Construct a RewardModel from a configuration dictionary.

        Args:
            config: Dictionary containing ``model`` section keys.

        Returns:
            Initialized RewardModel instance.
        """
        model_cfg = config["model"]
        return cls(
            model_name_or_path=model_cfg["name_or_path"],
            tokenizer_name_or_path=model_cfg.get("tokenizer_name_or_path"),
        )
