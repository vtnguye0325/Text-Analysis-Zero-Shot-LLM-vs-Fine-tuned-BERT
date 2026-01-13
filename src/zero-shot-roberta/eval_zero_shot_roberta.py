import os
import json
from typing import List, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report


# ----------------------------
# Config
# ----------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "../../data"   # adjust if your DeepJIT data is elsewhere
SLICES = ["Return", "Summary"]  # which DeepJIT slices to evaluate

MODEL_NAME = "roberta-base"
BATCH_SIZE = 16


# ----------------------------
# Dataset
# ----------------------------

class DeepJITSliceDataset(Dataset):
    """
    Wraps a DeepJIT slice (Return/Summary) test set for inference.

    Uses:
      - new_code_raw  -> text
      - new_comment_raw -> text_pair
      - label -> 0/1
    """

    def __init__(self, examples: List[Dict], tokenizer: AutoTokenizer, max_length: int = 256):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        code = ex["new_code_raw"]
        comment = ex["new_comment_raw"]
        label = int(ex["label"])

        enc = self.tokenizer(
            code,
            comment,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        return item


# ----------------------------
# Helpers
# ----------------------------

def load_deepjit_test_slice(slice_name: str) -> List[Dict]:
    """
    Load DeepJIT test data for a given slice (e.g., Return or Summary).

    Assumes structure:
      data/
        Return/test.json
        Summary/test.json
    where each file is ONE big JSON list (you already verified this).
    """
    path = os.path.join(DATA_ROOT, slice_name, "test.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Sanity: ensure required keys exist
    required_keys = {"label", "new_code_raw", "new_comment_raw"}
    missing = required_keys - set(data[0].keys())
    if missing:
        raise KeyError(f"Missing keys in {slice_name} test.json: {missing}")

    return data


def evaluate_roberta_on_slice(
    slice_name: str,
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
):
    print(f"\n=== Evaluating slice: {slice_name} ===")

    # 1) Load data
    examples = load_deepjit_test_slice(slice_name)

    # 2) Build dataset/dataloader
    dataset = DeepJITSliceDataset(examples, tokenizer, max_length=256)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3) Inference
    model.eval()
    model.to(DEVICE)

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits  # [B, 2]
            preds = torch.argmax(logits, dim=-1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    # 4) Metrics
    print(classification_report(all_labels, all_preds, digits=4))


# ----------------------------
# Main
# ----------------------------

def main():
    print(f"Using device: {DEVICE}")
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # num_labels=2 -> binary classification, head is randomly initialized
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    for slice_name in SLICES:
        evaluate_roberta_on_slice(slice_name, tokenizer, model)


if __name__ == "__main__":
    main()
