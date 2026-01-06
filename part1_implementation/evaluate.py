from __future__ import annotations

import argparse
import os
import json
import os
from typing import Dict, Any, List

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import yaml

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
import matplotlib.pyplot as plt

from model import ModelConfig, build_model, build_tokenizer


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_checkpoint(path: str, model) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }


class EvalCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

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
        encoded["labels"] = labels
        encoded["texts"] = texts
        return encoded


def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_texts = []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").to(device)
            texts = batch.pop("texts")
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_texts.extend(texts)
    metrics = compute_metrics(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    return metrics, cm, all_texts, all_labels, all_preds, all_probs


def save_error_analysis(path: str, texts: List[str], labels, preds, probs, max_examples: int = 20):
    errors = []
    for text, label, pred, prob in zip(texts, labels, preds, probs):
        if label != pred:
            errors.append(
                {
                    "text": text,
                    "label": int(label),
                    "pred": int(pred),
                    "confidence": float(max(prob)),
                }
            )
    errors = sorted(errors, key=lambda x: x["confidence"], reverse=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(errors[:max_examples], f, indent=2)


def visualize_attention(model, tokenizer, texts: List[str], device, out_dir: str, layer: int, average_heads: bool, max_length: int):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    for idx, text in enumerate(texts):
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = model(**encoded, output_attentions=True)
        attentions = outputs.attentions
        if not attentions:
            continue
        attn = attentions[layer][0]  # [heads, seq, seq]
        if average_heads:
            attn = attn.mean(dim=0)
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])

        plt.figure(figsize=(8, 6))
        plt.imshow(attn.cpu().numpy(), cmap="viridis")
        plt.xticks(range(len(tokens)), tokens, rotation=90, fontsize=6)
        plt.yticks(range(len(tokens)), tokens, fontsize=6)
        plt.colorbar()
        plt.title("Attention Heatmap")
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"attention_{idx}.png")
        plt.savefig(out_path)
        plt.close()


def run_edge_cases(model, tokenizer, edge_cases: List[str], device, max_length: int) -> List[Dict[str, Any]]:
    results = []
    model.eval()
    for text in edge_cases:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().tolist()
        pred = int(torch.argmax(outputs.logits, dim=-1)[0].item())
        results.append({"text": text, "pred": pred, "probs": probs})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = build_tokenizer(cfg["model"]["name"])
    model_cfg = ModelConfig(**cfg["model"])
    model = build_model(model_cfg)

    checkpoint_path = os.path.join(cfg["paths"]["checkpoint_dir"], "best.pt")
    load_checkpoint(checkpoint_path, model)

    dataset = load_dataset("glue", "sst2")
    test_set = dataset["validation"]

    collator = EvalCollator(tokenizer, max_length=cfg["model"]["max_length"])
    test_loader = DataLoader(
        test_set,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=collator,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    metrics, cm, texts, labels, preds, probs = evaluate_model(model, test_loader, device)
    os.makedirs(cfg["paths"]["output_dir"], exist_ok=True)

    with open(os.path.join(cfg["paths"]["output_dir"], "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "confusion_matrix": cm}, f, indent=2)

    save_error_analysis(cfg["paths"]["error_analysis_path"], texts, labels, preds, probs)

    visualize_attention(
        model,
        tokenizer,
        texts[: cfg["attention"]["max_examples"]],
        device,
        cfg["paths"]["attention_dir"],
        cfg["attention"]["layer"],
        cfg["attention"]["average_heads"],
        cfg["model"]["max_length"],
    )

    edge_case_results = run_edge_cases(model, tokenizer, cfg.get("edge_cases", []), device, cfg["model"]["max_length"])
    with open(cfg["paths"]["edge_case_path"], "w", encoding="utf-8") as f:
        json.dump(edge_case_results, f, indent=2)


if __name__ == "__main__":
    main()
