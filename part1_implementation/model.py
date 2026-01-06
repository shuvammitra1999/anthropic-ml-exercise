from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, Any

import torch

# Avoid torchvision import issues in text-only workloads.
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class ModelConfig:
    name: str
    num_labels: int
    max_length: int


def build_tokenizer(model_name: str):
    if not model_name:
        raise ValueError("model_name must be a non-empty string")
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_model(model_cfg: ModelConfig) -> torch.nn.Module:
    if model_cfg.num_labels < 2:
        raise ValueError("num_labels must be >= 2 for classification")
    return AutoModelForSequenceClassification.from_pretrained(
        model_cfg.name,
        num_labels=model_cfg.num_labels,
    )


def tokenize_batch(
    tokenizer,
    texts: list[str],
    max_length: int,
) -> Dict[str, torch.Tensor]:
    if not texts:
        raise ValueError("texts must be non-empty")
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
