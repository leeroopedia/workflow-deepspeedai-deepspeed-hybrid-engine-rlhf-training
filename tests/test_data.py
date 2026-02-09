"""Tests for dataset classes."""

import torch

from src.data.dataset import PreferenceDataset, PromptDataset, SFTDataset


class MockTokenizer:
    """Minimal tokenizer mock for testing."""

    def __init__(self) -> None:
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.pad_token_id = 0

    def __call__(self, text, **kwargs):
        max_length = kwargs.get("max_length", 16)
        ids = list(range(1, min(len(text.split()) + 1, max_length + 1)))
        ids = ids + [0] * (max_length - len(ids))
        ids = ids[:max_length]
        mask = [1 if x != 0 else 0 for x in ids]

        class Result:
            def __init__(self, ids, mask):
                self.data = {
                    "input_ids": torch.tensor([ids]),
                    "attention_mask": torch.tensor([mask]),
                }

            def __getitem__(self, key):
                return self.data[key]

        return Result(ids, mask)


def test_sft_dataset_length() -> None:
    tokenizer = MockTokenizer()
    ds = SFTDataset(
        prompts=["Hello", "World"],
        responses=["Hi", "Bye"],
        tokenizer=tokenizer,
        max_length=16,
    )
    assert len(ds) == 2


def test_sft_dataset_item_shape() -> None:
    tokenizer = MockTokenizer()
    ds = SFTDataset(
        prompts=["Hello world"],
        responses=["Hi there"],
        tokenizer=tokenizer,
        max_length=16,
    )
    item = ds[0]
    assert item["input_ids"].shape == (16,)
    assert item["attention_mask"].shape == (16,)
    assert item["labels"].shape == (16,)


def test_preference_dataset_keys() -> None:
    tokenizer = MockTokenizer()
    ds = PreferenceDataset(
        prompts=["Q"],
        chosen_responses=["Good"],
        rejected_responses=["Bad"],
        tokenizer=tokenizer,
        max_length=16,
    )
    item = ds[0]
    assert "chosen_input_ids" in item
    assert "rejected_input_ids" in item


def test_prompt_dataset() -> None:
    tokenizer = MockTokenizer()
    ds = PromptDataset(
        prompts=["Tell me a story", "Explain AI"],
        tokenizer=tokenizer,
        max_length=16,
    )
    assert len(ds) == 2
    item = ds[0]
    assert item["input_ids"].shape == (16,)
