import os
import json
import csv
from typing import List, Dict

# ----------------------------
# Config
# ----------------------------

DATA_ROOT = "../../data"        # Same as in deepseek.py
RESULTS_DIR = "results"         # Same as in deepseek.py
MODEL_NAME = "deepseek-coder-v2:16b"  # Adjust if needed
SLICES = ["Return", "Summary"]  # DeepJIT slices to inspect

OUT_CSV = "deepseek_misclassified_prompts.csv"


# ----------------------------
# Helpers
# ----------------------------

def load_deepjit_test_slice(slice_name: str) -> List[Dict]:
    """
    Load DeepJIT test data for a given slice.
    Assumes test.json is ONE big JSON list.
    """
    path = os.path.join(DATA_ROOT, slice_name, "test.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # sanity check for keys
    required = {"id", "label", "new_code_raw", "old_comment_raw"}
    missing = required - set(data[0].keys())
    if missing:
        raise KeyError(f"Missing keys in {slice_name} test.json: {missing}")

    return data


def build_user_prompt(code: str, comment: str) -> str:
    """
    Reconstruct the same user prompt used in deepseek.py.
    """
    return f"""Code:
{code}

Comment:
{comment}

Question: Is the comment consistent with the code?
Remember: output ONLY '0' for consistent or '1' for inconsistent.
"""


def load_predictions(slice_name: str) -> List[Dict]:
    """
    Load predictions from the JSONL file for a given slice.
    """
    fname = f"{slice_name}_{MODEL_NAME}_predictions.jsonl"
    path = os.path.join(RESULTS_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Predictions file not found: {path}")

    preds = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            preds.append(rec)
    return preds


# ----------------------------
# Main analysis
# ----------------------------

def main():
    all_rows_for_csv = []

    for slice_name in SLICES:
        print(f"\n=== Analyzing misclassifications for slice: {slice_name} ===")

        # 1) Load test data and build id -> example map
        examples = load_deepjit_test_slice(slice_name)
        id2ex = {ex["id"]: ex for ex in examples}

        # 2) Load predictions
        preds = load_predictions(slice_name)
        print(f"[{slice_name}] Loaded {len(preds)} prediction records.")

        # 3) Find misclassified examples
        misclassified = []
        for rec in preds:
            true_label = int(rec["label"])
            pred_label = int(rec["pred"])
            if true_label != pred_label:
                misclassified.append(rec)

        print(f"[{slice_name}] Misclassified examples: {len(misclassified)}")

        # 4) For each misclassified example, reconstruct prompt and collect row
        for rec in misclassified:
            ex_id = rec["id"]
            true_label = int(rec["label"])
            pred_label = int(rec["pred"])

            if ex_id not in id2ex:
                print(f"[WARN] id {ex_id} from predictions not found in test data for {slice_name}")
                continue

            ex = id2ex[ex_id]
            code = ex["new_code_raw"]
            comment = ex["old_comment_raw"]  # detection uses OLD comment
            prompt = build_user_prompt(code, comment)

            # Print to stdout (optional)
            print("-" * 80)
            print(f"Slice: {slice_name}")
            print(f"ID: {ex_id}")
            print(f"True label: {true_label}  |  Predicted: {pred_label}")
            print("PROMPT:")
            print(prompt)
            print("-" * 80)

            # Collect for CSV
            all_rows_for_csv.append({
                "slice": slice_name,
                "id": ex_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "code": code,
                "old_comment": comment,
                "prompt": prompt,
            })

    # 5) Save all misclassified prompts to a CSV
    if all_rows_for_csv:
        fieldnames = ["slice", "id", "true_label", "pred_label",
                      "code", "old_comment", "prompt"]

        with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows_for_csv)

        print(f"\nSaved {len(all_rows_for_csv)} misclassified prompts to {OUT_CSV}")
    else:
        print("\nNo misclassified examples found; CSV not created.")


if __name__ == "__main__":
    main()
