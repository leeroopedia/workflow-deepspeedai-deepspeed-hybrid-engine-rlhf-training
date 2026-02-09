"""Actor (policy) model for RLHF with optional LoRA.

The actor model generates responses and is updated via PPO. When used with
DeepSpeed's Hybrid Engine, it automatically switches between inference-optimized
generation and gradient-enabled training.
"""

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class ActorModel(nn.Module):
    """Causal language model acting as the RLHF policy.

    Wraps a HuggingFace causal LM and exposes forward/generate methods
    along with optional LoRA application via the ``peft`` library.

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        tokenizer_name_or_path: Tokenizer identifier. Defaults to the model path.
        use_lora: Whether to apply LoRA adapters for parameter-efficient training.
        lora_rank: LoRA rank (dimension of low-rank matrices).
        lora_alpha: LoRA scaling factor.
        lora_dropout: Dropout probability in LoRA layers.
        lora_target_modules: Module name patterns to apply LoRA to.
        dtype: Model precision (e.g., ``torch.float16``).
    """

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_name_or_path: Optional[str] = None,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[list] = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.model_name_or_path = model_name_or_path

        logger.info("Loading actor model from %s", model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path or model_name_or_path
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if use_lora:
            self._apply_lora(lora_rank, lora_alpha, lora_dropout, lora_target_modules)

    def _apply_lora(
        self,
        rank: int,
        alpha: int,
        dropout: float,
        target_modules: Optional[list],
    ) -> None:
        """Apply LoRA adapters to the model using the peft library."""
        from peft import LoraConfig, get_peft_model

        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]

        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lora_config)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "LoRA applied: %d trainable / %d total params (%.2f%%)",
            trainable, total, 100.0 * trainable / total,
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any
    ) -> Any:
        """Forward pass returning model outputs with logits.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len).

        Returns:
            CausalLMOutputWithPast with logits and optional loss.
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Generate token sequences from prompts.

        When wrapped in DeepSpeed's Hybrid Engine and in eval mode, this uses
        optimized inference kernels automatically.

        Args:
            input_ids: Prompt token IDs of shape (batch, prompt_len).
            **kwargs: HuggingFace generation arguments (max_new_tokens, etc.).

        Returns:
            Generated token IDs of shape (batch, total_len).
        """
        return self.model.generate(input_ids=input_ids, **kwargs)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ActorModel":
        """Construct an ActorModel from a configuration dictionary.

        Args:
            config: Dictionary containing ``model`` section keys.

        Returns:
            Initialized ActorModel instance.
        """
        model_cfg = config["model"]
        return cls(
            model_name_or_path=model_cfg["name_or_path"],
            tokenizer_name_or_path=model_cfg.get("tokenizer_name_or_path"),
            use_lora=model_cfg.get("use_lora", False),
            lora_rank=model_cfg.get("lora_rank", 16),
            lora_alpha=model_cfg.get("lora_alpha", 32),
            lora_dropout=model_cfg.get("lora_dropout", 0.05),
            lora_target_modules=model_cfg.get("lora_target_modules"),
        )
