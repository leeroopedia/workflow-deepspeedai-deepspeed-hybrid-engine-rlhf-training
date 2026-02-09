"""General-purpose helper utilities for distributed RLHF training."""

import random
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across all libraries.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_rank_0(message: str, rank: Optional[int] = None) -> None:
    """Print a message only on rank 0 to avoid duplicated output.

    Args:
        message: String to print.
        rank: Override rank value. If None, reads from distributed state.
    """
    if rank is None:
        rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        print(message, flush=True)


def get_all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average a tensor across all distributed ranks.

    Args:
        tensor: Input tensor to reduce.

    Returns:
        Tensor with averaged values across all ranks.
    """
    if not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor = tensor / dist.get_world_size()
    return tensor


def gather_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Extract log probabilities of the chosen tokens from model logits.

    Args:
        logits: Model output logits of shape (batch, seq_len, vocab_size).
        labels: Token IDs of shape (batch, seq_len).

    Returns:
        Log probabilities of shape (batch, seq_len).
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    per_token_log_probs = torch.gather(
        log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)
    return per_token_log_probs
