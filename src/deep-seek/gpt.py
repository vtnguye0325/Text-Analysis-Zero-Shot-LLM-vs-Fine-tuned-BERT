#!/usr/bin/env python
"""
Test GPT on DeepJIT (Summary + Return) using OpenAI API.

For each example, we send:
  - new_comment_raw
  - new_code_raw

We ask GPT: Are they consistent? (Yes/No)
Then convert to label: 0 = consistent, 1 = inconsistent.
"""

import os
import json
import time
from typing import List, Dict

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from openai import OpenAI
import csv


# ------------- CONFIG -------------

DATA_DIRS = {
    "Return": "../../data/Return",      # change to your actual paths
    "Summary": "../../data/Summary",
}

MODEL_NAME = "gpt-5-mini"      # choose any available GPT model
MAX_SAMPLES = 100               # e.g. 500 for a quick run; None = all
OUTPUT_CSV = "results/gpt_test_predictions.csv"

# Rate limiting / politeness
SLEEP_BETWEEN_CALLS = 0.1        # seconds; tune as needed

# ------------- DATA LOADING -------------

def load_split(split: str) -> List[Dict]:
    all_examples: List[Dict] = []
    for name, d in DATA_DIRS.items():
        path = os.path.join(d, f"{split}.json")
        if not os.path.exists(path):
            print(f"[WARN] {path} not found, skipping.")
            continue
        with open(path, "r") as f:
            data = json.load(f)
        for ex in data:
            ex["__source"] = name
        all_examples.extend(data)
        print(f"[INFO] Loaded {len(data)} {split} examples from {path}")
    print(f"[INFO] Total {split} examples: {len(all_examples)}")
    return all_examples


def build_prompt(ex: dict) -> str:
    comment = ex.get("new_comment_raw", "")
    code = ex.get("new_code_raw", "")
    return f"""Decide whether the following code and comment are semantically consistent.

If they are consistent, answer: 0
If they are inconsistent, answer: 1

Answer with a single character only: 0 or 1.

COMMENT:
{comment}

CODE:
{code}
"""


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
    return OpenAI(api_key=api_key)

def gpt_predict_label(client, prompt: str):
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Reply with a single character: 0 (consistent) or 1 (inconsistent)."
            },
            {"role": "user", "content": prompt},
        ]
    )

    content = resp.choices[0].message.content.strip()

    # parse first valid 0/1 we see
    for ch in content:
        if ch == "0":
            return 0, content
        if ch == "1":
            return 1, content

    # fallback (rare)
    return 1, content



def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    print("[INFO] Loading DeepJIT test data (Summary + Return)...")
    test_examples = load_split("test")

    if MAX_SAMPLES is not None:
        test_examples = test_examples[:MAX_SAMPLES]
        print(f"[INFO] Using only first {len(test_examples)} samples for this run.")

    client = get_client()

    ids, sources = [], []
    true_labels, pred_labels, raw_answers = [], [], []

    print(f"[INFO] Querying model={MODEL_NAME} on {len(test_examples)} examples...")

    os.makedirs("results", exist_ok=True)
    csv_path = "results/gpt_live_predictions.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "source", "true_label", "pred", "raw_answer"])

    for i, ex in enumerate(test_examples, start=1):
        ex_id = ex.get("id")
        src = ex.get("__source")
        true_label = int(ex["label"])

        prompt = build_prompt(ex)

        try:
            pred, raw = gpt_predict_label(client, prompt)
        except Exception as e:
            pred = None
            raw = f"ERROR: {e}"

        # save immediately
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ex_id, src, true_label, pred, raw])

        if i % 20 == 0:
            print(f"[INFO] Processed {i}/{len(test_examples)}")

        time.sleep(SLEEP_BETWEEN_CALLS)

    # Filter out any failed predictions for metrics
    valid_idx = [i for i, p in enumerate(pred_labels) if p is not None]
    y_true = [true_labels[i] for i in valid_idx]
    y_pred = [pred_labels[i] for i in valid_idx]

    print("[INFO] Done querying GPT. Computing metrics...")
    print("[RESULT] F1 (binary):", f1_score(y_true, y_pred, average="binary"))
    print(classification_report(y_true, y_pred, digits=4))

    df = pd.DataFrame({
        "id": ids,
        "source": sources,
        "label": true_labels,
        "pred": pred_labels,
        "raw_answer": raw_answers,
    })
    df.to_csv(OUTPUT_CSV, index=False)
    print("[INFO] Saved predictions to", OUTPUT_CSV)


if __name__ == "__main__":
    main()