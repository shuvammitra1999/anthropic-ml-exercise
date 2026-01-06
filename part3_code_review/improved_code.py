from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    vocab_size: int
    d_model: int = 512
    nhead: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    max_len: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    pad_token_id: int = 0
    device: str = "cpu"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerLM(nn.Module):
    def __init__(self, cfg: TrainConfig) -> None:
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.pos_encoding = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, cfg.num_layers)
        self.fc = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)

        seq_len = input_ids.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device), diagonal=1).bool()
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        return self.fc(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    cfg: TrainConfig,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(cfg.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(cfg.device)

        # Next-token prediction
        logits = model(input_ids[:, :-1], attention_mask[:, :-1] if attention_mask is not None else None)
        targets = input_ids[:, 1:]

        loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, cfg: TrainConfig) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(cfg.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(cfg.device)
            logits = model(input_ids[:, :-1], attention_mask[:, :-1] if attention_mask is not None else None)
            targets = input_ids[:, 1:]
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            total_loss += loss.item()
    return total_loss / max(1, len(loader))


def build_model_and_optimizer(cfg: TrainConfig):
    model = TransformerLM(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(ignore_index=cfg.pad_token_id)
    return model, optimizer, loss_fn


# Example usage (pseudo):
# cfg = TrainConfig(vocab_size=10000, device="cuda" if torch.cuda.is_available() else "cpu")
# model, optimizer, loss_fn = build_model_and_optimizer(cfg)
# train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, cfg)
# val_loss = evaluate(model, val_loader, loss_fn, cfg)
