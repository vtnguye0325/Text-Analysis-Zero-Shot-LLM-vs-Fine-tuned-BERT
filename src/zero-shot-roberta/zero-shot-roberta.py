import json
import math
import os

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
import pandas as pd
from tqdm import tqdm


# ========= Config =========
TEST_PATH = "../data/Return/test.json"        # adjust if needed
OUTPUT_CSV = "roberta_return_test_similarity.csv"
MODEL_NAME = "roberta-base"
BATCH_SIZE = 8
MAX_LEN = 256   # you can bump this if your GPU allows


# ========= Dataset =========
class DeepJITReturnTest(Dataset):
    def __init__(self, path):
        with open(path, "r") as f:
            self.data = json.load(f)  # list[dict]
        # make sure IDs exist; if not, synthesize
        for i, ex in enumerate(self.data):
            if "id" not in ex:
                ex["id"] = i

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        code = ex["new_code_raw"]
        comment = ex["new_comment_raw"]
        label = ex["label"]
        ex_id = ex["id"]
        return {
            "id": ex_id,
            "code": code,
            "comment": comment,
            "label": label,
        }


# ========= Helpers =========
def mean_pool(last_hidden_state, attention_mask):
    # last_hidden_state: [B, T, H]; attention_mask: [B, T]
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def cosine_similarity(a, b):
    # a, b: [B, H]
    a_norm = a / (a.norm(dim=1, keepdim=True) + 1e-9)
    b_norm = b / (b.norm(dim=1, keepdim=True) + 1e-9)
    return (a_norm * b_norm).sum(dim=1)  # [B]


# ========= Main =========
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    print(f"[INFO] Loading dataset from {TEST_PATH}")
    dataset = DeepJITReturnTest(TEST_PATH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"[INFO] Loading tokenizer & model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    all_ids = []
    all_labels = []
    all_sims = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding with RoBERTa"):
            codes = batch["code"]
            comments = batch["comment"]
            labels = batch["label"]
            ids = batch["id"]

            # ---- encode code ----
            code_enc = tokenizer(
                list(codes),
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)

            code_out = model(**code_enc)
            code_emb = mean_pool(code_out.last_hidden_state, code_enc.attention_mask)

            # ---- encode comment ----
            com_enc = tokenizer(
                list(comments),
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)

            com_out = model(**com_enc)
            com_emb = mean_pool(com_out.last_hidden_state, com_enc.attention_mask)

            # ---- cosine similarity ----
            sims = cosine_similarity(code_emb, com_emb).cpu().tolist()

            all_ids.extend([str(i) for i in ids])
            all_labels.extend([int(l) for l in labels])
            all_sims.extend(sims)

    print("[INFO] Saving CSV:", OUTPUT_CSV)
    df = pd.DataFrame(
        {
            "id": all_ids,
            "label": all_labels,
            "similarity": all_sims,
        }
    )
    df.to_csv(OUTPUT_CSV, index=False)
    print("[DONE] Wrote", OUTPUT_CSV)
    print(df.head())


if __name__ == "__main__":
    main()
