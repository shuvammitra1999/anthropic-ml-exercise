from __future__ import annotations

import argparse
import os
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datasets import load_dataset
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import yaml

from model import ModelConfig, build_model, build_tokenizer, set_seed


@dataclass
class TrainConfig:
    seed: int
    paths: Dict[str, str]
    model: Dict[str, Any]
    training: Dict[str, Any]
    regularization: Dict[str, Any]
    ablation: Dict[str, Any]
    logging: Dict[str, Any]
    attention: Dict[str, Any]
    edge_cases: list[str]


def load_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    # Coerce numeric fields that may be parsed as strings
    raw["training"]["learning_rate"] = float(raw["training"]["learning_rate"])
    raw["training"]["weight_decay"] = float(raw["training"]["weight_decay"])
    return TrainConfig(**raw)


def prepare_output_dirs(paths: Dict[str, str]) -> None:
    for key, path in paths.items():
        if path:
            _, ext = os.path.splitext(path)
            if ext:
                parent = os.path.dirname(path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
            else:
                os.makedirs(path, exist_ok=True)


class SentimentCollator:
    def __init__(self, tokenizer, max_length: int, word_dropout_prob: float, disable_word_dropout: bool):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.word_dropout_prob = word_dropout_prob
        self.disable_word_dropout = disable_word_dropout
        self.mask_token_id = tokenizer.mask_token_id

    def _apply_word_dropout(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.disable_word_dropout or self.word_dropout_prob <= 0:
            return input_ids
        if self.mask_token_id is None:
            return input_ids
        # Avoid dropping special tokens
        special_tokens_mask = torch.tensor(
            [self.tokenizer.get_special_tokens_mask(seq.tolist(), already_has_special_tokens=True) for seq in input_ids]
        )
        dropout_mask = (
            torch.rand(input_ids.shape) < self.word_dropout_prob
        ) & (special_tokens_mask == 0)
        input_ids = input_ids.clone()
        input_ids[dropout_mask] = self.mask_token_id
        return input_ids

    def __call__(self, batch):
        texts = [example["sentence"] for example in batch]
        labels = torch.tensor([example["label"] for example in batch], dtype=torch.long)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["input_ids"] = self._apply_word_dropout(encoded["input_ids"])
        encoded["labels"] = labels
        return encoded


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }


def evaluate(model, dataloader, device) -> Tuple[Dict[str, float], float]:
    model.eval()
    all_preds = []
    all_labels = []
    losses = []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1)
            losses.append(loss.item())
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    metrics = compute_metrics(all_labels, all_preds)
    avg_loss = float(sum(losses) / max(1, len(losses)))
    return metrics, avg_loss


def save_checkpoint(path: str, model, optimizer, scheduler, epoch: int, best_metric: float) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
        },
        path,
    )


def load_checkpoint(path: str, model, optimizer, scheduler) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    return ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    prepare_output_dirs(cfg.paths)
    set_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tokenizer = build_tokenizer(cfg.model["name"])
    model_cfg = ModelConfig(**cfg.model)
    model = build_model(model_cfg)

    dataset = load_dataset("glue", "sst2")
    train_set = dataset["train"]
    val_set = dataset["validation"]
    max_train = cfg.training.get("max_train_samples")
    max_val = cfg.training.get("max_val_samples")
    if max_train:
        train_set = train_set.select(range(min(max_train, len(train_set))))
    if max_val:
        val_set = val_set.select(range(min(max_val, len(val_set))))

    collator = SentimentCollator(
        tokenizer,
        max_length=cfg.model["max_length"],
        word_dropout_prob=cfg.regularization["word_dropout_prob"],
        disable_word_dropout=cfg.ablation["disable_word_dropout"],
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training["batch_size"],
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.training["batch_size"],
        shuffle=False,
        collate_fn=collator,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training["learning_rate"],
        weight_decay=cfg.training["weight_decay"],
    )

    total_steps = len(train_loader) * cfg.training["num_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg.training["warmup_steps"],
        num_training_steps=total_steps,
    )

    writer = SummaryWriter(cfg.paths["log_dir"]) if cfg.logging.get("use_tensorboard", True) else None

    best_val_metric = -1.0
    start_epoch = 0
    ckpt_path = os.path.join(cfg.paths["checkpoint_dir"], "last.pt")
    if args.resume or cfg.training.get("resume_from_checkpoint", False):
        if os.path.exists(ckpt_path):
            ckpt = load_checkpoint(ckpt_path, model, optimizer, scheduler)
            start_epoch = ckpt["epoch"] + 1
            best_val_metric = ckpt.get("best_metric", -1.0)

    patience = cfg.training["early_stopping_patience"]
    patience_counter = 0

    for epoch in range(start_epoch, cfg.training["num_epochs"]):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch, labels=labels)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item()
            if writer and step % cfg.training["log_every_n_steps"] == 0:
                global_step = epoch * len(train_loader) + step
                writer.add_scalar("train/loss", loss.item(), global_step)
            if step % cfg.training["log_every_n_steps"] == 0:
                print(f"epoch {epoch+1} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        train_time = time.time() - start_time
        val_metrics, val_loss = evaluate(model, val_loader, device)

        if writer:
            writer.add_scalar("val/loss", val_loss, epoch)
            for k, v in val_metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            writer.add_scalar("train/epoch_time_sec", train_time, epoch)

        improved = val_metrics["accuracy"] > best_val_metric
        if improved:
            best_val_metric = val_metrics["accuracy"]
            patience_counter = 0
            if cfg.training["save_best_only"]:
                save_checkpoint(os.path.join(cfg.paths["checkpoint_dir"], "best.pt"), model, optimizer, scheduler, epoch, best_val_metric)
        else:
            patience_counter += 1

        save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch, best_val_metric)

        if patience_counter >= patience:
            break

    if writer:
        writer.close()

    with open(os.path.join(cfg.paths["output_dir"], "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"best_val_accuracy": best_val_metric}, f, indent=2)


if __name__ == "__main__":
    main()
