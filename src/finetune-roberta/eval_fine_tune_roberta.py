#!/usr/bin/env python
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
)

from transformers import RobertaTokenizerFast, RobertaForSequenceClassification


# ----------------------------
# Dataset
# ----------------------------
class DeepJITTestDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        code = ex["new_code_raw"]
        comment = ex["new_comment_raw"]

        enc = self.tokenizer(
            code,
            comment,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

        # labels are optional in test.json
        if "label" in ex:
            item["labels"] = torch.tensor(int(ex["label"]), dtype=torch.long)

        return item


# ----------------------------
# Inference
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Path to fine-tuned RoBERTa dir (e.g., roberta_return_out/best)",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        required=True,
        help="Path to DeepJIT test.json",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="roberta_test_predictions.csv",
        help="Where to save CSV with predictions",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print(f"Loading test data from {args.test_file} ...")
    with open(args.test_file) as f:
        test_data = json.load(f)
    print(f"Test samples: {len(test_data)}")

    # Load tokenizer & model
    print(f"Loading model from {args.model_dir} ...")
    tokenizer = RobertaTokenizerFast.from_pretrained(args.model_dir)
    model = RobertaForSequenceClassification.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    # Dataset & loader
    test_dataset = DeepJITTestDataset(test_data, tokenizer, max_len=args.max_len)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    all_rows = []
    all_labels = []
    all_preds = []
    all_probs_1 = []

    idx_global = 0

    softmax = torch.nn.Softmax(dim=-1)

    print("Running inference...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Infer"):
            batch_inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }

            outputs = model(**batch_inputs)
            logits = outputs.logits
            probs = softmax(logits)  # shape: [B, 2]

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            prob_1 = probs[:, 1].cpu().numpy()

            batch_size = preds.shape[0]

            for i in range(batch_size):
                ex = test_data[idx_global + i]
                row = {
                    "idx": idx_global + i,
                    "id": ex.get("id", None),
                    "pred_label": int(preds[i]),
                    "prob_1": float(prob_1[i]),
                }
                if "label" in ex:
                    true_label = int(ex["label"])
                    row["true_label"] = true_label
                    all_labels.append(true_label)
                    all_preds.append(int(preds[i]))
                    all_probs_1.append(float(prob_1[i]))

                all_rows.append(row)

            idx_global += batch_size

    # Save CSV
    df = pd.DataFrame(all_rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved predictions to {args.output_csv}")

    # Metrics if labels exist
    if len(all_labels) > 0:
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs_1)

        # Basic metrics
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        print("\n=== Test Metrics (binary, positive = 1) ===")
        print(f"Accuracy      : {acc:.4f}")
        print(f"Precision (1) : {p:.4f}")
        print(f"Recall (1)    : {r:.4f}")
        print(f"F1 (1)        : {f1:.4f}")

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        print("\nConfusion Matrix (rows=true, cols=pred)")
        print("          Pred 0    Pred 1")
        print(f"True 0 |  {tn:7d}  {fp:7d}")
        print(f"True 1 |  {fn:7d}  {tp:7d}")

        # Per-class report
        print("\n=== Classification Report (per class) ===")
        print(classification_report(y_true, y_pred, digits=4))

        # Prob-based metrics
        try:
            roc = roc_auc_score(y_true, y_prob)
            ap = average_precision_score(y_true, y_prob)
            print("\n=== Probabilistic Metrics ===")
            print(f"ROC AUC (prob_1)     : {roc:.4f}")
            print(f"Average Precision (1): {ap:.4f}")
        except ValueError as e:
            # Happens if only 1 class is present in y_true
            print("\nROC AUC / AP not available:", str(e))

        # Class balance
        pos_rate = y_true.mean()
        print(f"\nClass balance: positive rate = {pos_rate:.4f}")

    else:
        print("No labels found in test data; metrics not computed.")


if __name__ == "__main__":
    main()
