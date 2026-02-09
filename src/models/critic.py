"""Critic (value) model for PPO in RLHF.

The critic estimates the value function V(s) for each token position,
providing the baseline for advantage estimation in PPO.
"""

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class CriticModel(nn.Module):
    """Value function model that estimates expected returns.

    Built on top of a causal LM backbone with the language modeling head
    replaced by a scalar value head.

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
        logger.info("Loading critic model from %s", model_name_or_path)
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
        # Replace the LM head with a single scalar output
        self.value_head = nn.Linear(hidden_size, 1, dtype=dtype)
        nn.init.zeros_(self.value_head.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute per-token value estimates.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len).

        Returns:
            Values tensor of shape (batch, seq_len).
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )
        hidden_states = outputs.hidden_states[-1]
        values = self.value_head(hidden_states).squeeze(-1)
        return values

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CriticModel":
        """Construct a CriticModel from a configuration dictionary.

        Args:
            config: Dictionary containing ``model`` section keys.

        Returns:
            Initialized CriticModel instance.
        """
        model_cfg = config["model"]
        return cls(
            model_name_or_path=model_cfg["name_or_path"],
            tokenizer_name_or_path=model_cfg.get("tokenizer_name_or_path"),
        )
