import os
import json
import time
import requests
from typing import List, Dict

from sklearn.metrics import classification_report


# ----------------------------
# Config
# ----------------------------

OLLAMA_PORT = os.environ.get("OLLAMA_PORT", "11434")
OLLAMA_URL = f"http://localhost:{OLLAMA_PORT}/api/chat"

MODEL_NAME = "deepseek-coder-v2:16b"

DATA_ROOT = "../../data"   # folder where DeepJIT data lives
SLICES = ["Return", "Summary"]  # DeepJIT slices to evaluate

# For safety in case of hiccups
MAX_RETRIES = 3
SLEEP_BETWEEN_CALLS = 0.0  # increase if you need to slow down

# <<< added: checkpoint config
RESULTS_DIR = "results"
SAVE_EVERY = 100  # just for logging; we actually save every sample


# ----------------------------
# Data loading
# ----------------------------

def load_deepjit_test_slice(slice_name: str) -> List[Dict]:
    """
    Load DeepJIT test data for a given slice (e.g., Return or Summary).

    Assumes:
        ../../data/
          Return/test.json
          Summary/test.json
    where test.json is ONE big JSON list (you already verified this).
    """
    path = os.path.join(DATA_ROOT, slice_name, "test.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # sanity check for keys
    # <<< added "id" to required so resume is robust
    required = {"id", "label", "new_code_raw", "old_comment_raw"}
    missing = required - set(data[0].keys())
    if missing:
        raise KeyError(f"Missing keys in {slice_name} test.json: {missing}")

    return data


# ----------------------------
# Ollama call
# ----------------------------

SYSTEM_PROMPT = (
    "You are a strict binary classifier for code-comment consistency.\n"
    "You will be given a Java method and its comment.\n"
    "If the comment accurately describes the behavior of the code, output 0.\n"
    "If the comment does NOT accurately describe the behavior of the code, output 1.\n"
    "Output ONLY a single digit: 0 or 1. No explanation, no extra text."
)


def build_user_prompt(code: str, comment: str) -> str:
    return f"""Code:
{code}

Comment:
{comment}

Question: Is the comment consistent with the code?
Remember: output ONLY '0' for consistent or '1' for inconsistent.
"""


def call_ollama_binary(prompt: str) -> int:
    """
    Call Ollama gpt-oss and force parse to 0 or 1.
    Returns:
        0 or 1
    Raises:
        RuntimeError if unable to get a valid response after retries.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["message"]["content"].strip()
            # force to first char; model instructed to output exactly "0" or "1"
            c = content[0]
            if c == "0":
                return 0
            if c == "1":
                return 1
            # If content is weird, try to find '0' or '1' inside
            if "0" in content and "1" not in content:
                return 0
            if "1" in content and "0" not in content:
                return 1
            print(f"[WARN] Unexpected content from model: {content!r}")
        except Exception as e:
            print(f"[ERROR] Ollama call failed (attempt {attempt}/{MAX_RETRIES}): {e}")

        time.sleep(1.0)

    raise RuntimeError("Failed to get valid 0/1 response from Ollama after retries.")


# ----------------------------
# Evaluation
# ----------------------------

def evaluate_slice(slice_name: str):
    print(f"\n=== Evaluating slice: {slice_name} ===")
    examples = load_deepjit_test_slice(slice_name)

    # <<< added: prepare results dir and path
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{slice_name}_{MODEL_NAME}_predictions.jsonl")

    # <<< added: load existing results to support resume
    completed_ids = set()
    if os.path.exists(out_path):
        print(f"[{slice_name}] Found existing results at {out_path}, loading for resume...")
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    completed_ids.add(rec["id"])
                except Exception as e:
                    print(f"[WARN] Failed to parse line in {out_path}: {e}")
        print(f"[{slice_name}] Already have predictions for {len(completed_ids)} examples.")

    # <<< open output file in append mode
    f_out = open(out_path, "a", encoding="utf-8")

    processed_this_run = 0

    for i, ex in enumerate(examples, start=1):
        ex_id = ex["id"]
        # skip already processed examples
        if ex_id in completed_ids:
            continue

        code = ex["new_code_raw"]
        comment = ex["old_comment_raw"]
        label = int(ex["label"])

        prompt = build_user_prompt(code, comment)

        try:
            pred = call_ollama_binary(prompt)
        except RuntimeError as e:
            print(f"[FATAL] Skipping example {i} (id={ex_id}) due to repeated failures: {e}")
            continue

        # <<< added: write result immediately so we can resume if killed
        rec = {
            "id": ex_id,
            "label": label,
            "pred": pred,
        }
        f_out.write(json.dumps(rec) + "\n")
        f_out.flush()  # ensure it hits disk
        os.fsync(f_out.fileno())

        processed_this_run += 1
        if processed_this_run % SAVE_EVERY == 0:
            print(f"[{slice_name}] Processed {processed_this_run} new examples this run...")

        if SLEEP_BETWEEN_CALLS > 0:
            time.sleep(SLEEP_BETWEEN_CALLS)

    f_out.close()

    # <<< added: recompute metrics from the full results file (old + new)
    all_labels = []
    all_preds = []
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                all_labels.append(int(rec["label"]))
                all_preds.append(int(rec["pred"]))
            except Exception as e:
                print(f"[WARN] Failed to parse line in {out_path} while computing metrics: {e}")

    print(f"\n[{slice_name}] Evaluation finished. Total examples with predictions: {len(all_labels)}")
    if all_labels:
        print(classification_report(all_labels, all_preds, digits=4))
    else:
        print(f"[{slice_name}] No predictions available to compute metrics.")


def main():
    print(f"Using Ollama model: {MODEL_NAME}")
    print(f"Endpoint: {OLLAMA_URL}")

    for slice_name in SLICES:
        evaluate_slice(slice_name)


if __name__ == "__main__":
    main()
