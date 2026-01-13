#!/usr/bin/env python
"""
Fine-tune roberta-base on DeepJIT (Summary + Return) for binary inconsistency detection.

Input text = new_comment_raw + [SEP] + new_code_raw
Label      = ex["label"] (0 = consistent, 1 = inconsistent)
"""

import os
import json
import random
from typing import List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import classification_report, f1_score


# ---------------------------
# Config
# ---------------------------
DATA_DIRS = {
    "Return": "../../data/Return",     # change to "data/return" if needed
    "Summary": "../../data/Summary",   # change to "data/summary" if needed
}

MODEL_NAME = "roberta-base"
MAX_LENGTH = 512
BATCH_SIZE = 8
NUM_EPOCHS = 2
LR = 2e-5
WARMUP_RATIO = 0.1
OUTPUT_DIR = "roberta_deepjit_summary_return"

SEED = 42


# ---------------------------
# Utils
# ---------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(split: str) -> List[Dict]:
    """Load and concatenate given split from all configured data dirs."""
    all_examples: List[Dict] = []
    for name, d in DATA_DIRS.items():
        path = os.path.join(d, f"{split}.json")
        if not os.path.exists(path):
            print(f"[WARN] {path} not found, skipping.")
            continue
        with open(path, "r") as f:
            data = json.load(f)  # DeepJIT files are a big JSON list
        # Optionally annotate source/type
        for ex in data:
            ex["__source"] = name
        all_examples.extend(data)
        print(f"[INFO] Loaded {len(data)} examples from {path}")
    print(f"[INFO] Total {split} examples: {len(all_examples)}")
    return all_examples


# ---------------------------
# Dataset
# ---------------------------
class DeepJITRobertaDataset(Dataset):
    def __init__(self, examples: List[Dict]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        ex = self.examples[idx]

        # You can change this concatenation if you want a different format
        comment = ex.get("new_comment_raw", "")
        code = ex.get("new_code_raw", "")
        label = int(ex["label"])

        # Keep it raw here; tokenization done in collate_fn
        text = f"{comment}\n\n<code>\n{code}\n</code>"

        return {
            "text": text,
            "label": label,
        }


def build_collate_fn(tokenizer: RobertaTokenizerFast, max_length: int):
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        enc["labels"] = labels
        return enc

    return collate


# ---------------------------
# Training / Evaluation
# ---------------------------
def train_one_epoch(
    model: RobertaForSequenceClassification,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler,
    device: torch.device,
    epoch: int,
):
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        loss.backward()

        total_loss += loss.item()

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if (step + 1) % 50 == 0:
            avg = total_loss / (step + 1)
            print(f"[epoch {epoch}] step {step+1}/{len(dataloader)}, loss={avg:.4f}")

    avg_loss = total_loss / len(dataloader)
    print(f"[epoch {epoch}] train loss: {avg_loss:.4f}")
    return avg_loss


def evaluate(
    model: RobertaForSequenceClassification,
    dataloader: DataLoader,
    device: torch.device,
):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].numpy().tolist()
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()

            all_labels.extend(labels)
            all_preds.extend(preds)

    f1 = f1_score(all_labels, all_preds, average="binary")
    print("[VAL] F1 (binary):", f1)
    print(classification_report(all_labels, all_preds, digits=4))
    return f1


# ---------------------------
# Main
# ---------------------------
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Using device:", device)

    print("[INFO] Loading data...")
    train_examples = load_split("train")
    valid_examples = load_split("valid")

    train_dataset = DeepJITRobertaDataset(train_examples)
    valid_dataset = DeepJITRobertaDataset(valid_examples)

    tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME)
    collate_fn = build_collate_fn(tokenizer, MAX_LENGTH)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
    )

    print("[INFO] Loading model...")
    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )
    model.to(device)

    # Optimizer & scheduler
    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_f1 = 0.0
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        f1 = evaluate(model, valid_loader, device)

        if f1 > best_f1:
            best_f1 = f1
            save_path = os.path.join(OUTPUT_DIR, "best_model")
            print(f"[INFO] New best F1={f1:.4f}, saving to {save_path}")
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

    print("[INFO] Training finished. Best F1:", best_f1)


if __name__ == "__main__":
    main()
