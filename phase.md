## 🧭 Phase 1: Set Up the Environment
# ✅ **Phase 2 Summary — DeepJIT Data Inspection**
In Phase 2, we successfully loaded and inspected the **Return/** portion of the DeepJIT dataset. The dataset file (`train.json`, `valid.json`, `test.json`) is structured as **one large JSON list**, where each element is a dictionary containing:

* **`label`** – binary drift label (1 = inconsistent, 0 = consistent)
* **`old_code_raw` / `new_code_raw`** – code before and after the commit
* **`old_comment_raw` / `new_comment_raw`** – comment before and after the commit
* **`comment_type`** – always `@return` for this dataset slice
* **tokenized/diff features** (which we ignore for our project)

We confirmed the keys and built a DataFrame from this list.
At this point we have:

* A clean understanding of the dataset structure
* Verified access to raw code and raw comments
* Identified the subset (clean test) for high-quality LLM evaluation
## ⚙️ Phase 3: Reproduce Baseline Results

NO NEED

## 🧠 Phase 4: Prepare Data for LLM Evaluation

Now reformat the dataset into something GPT/CodeBERT/StarCoder can read easily.

### 1️⃣ Convert to simple text prompt format

```python
import json

with open("data/return/test.json") as f:
    for line in f:
        ex = json.loads(line)
        prompt = f"""
Code:
{ex['new_code']}

Comment:
{ex['old_comment']}

Question: Are the code and comment consistent? Answer yes or no.
"""
        print(prompt)
        break
```

### 2️⃣ Save as `deepjit_prompts.jsonl`:

Each record → `{ "prompt": ..., "label": 0/1 }`

This will be your evaluation input for LLM calls.

---

## 📊 Phase 5: Run Experiments

You now have two clear branches:

### **A. Traditional Baselines**

* Compute **text similarity** between code & comment embeddings.
* Use **AST diffs** (from GumTree) to detect variable/method renames.
* Compare their F1 scores to the paper’s BiLSTM baseline.

### **B. LLM Evaluation**

* Feed prompts from Phase 4 into GPT/StarCoder or CodeBERT (`transformers` pipeline).
* Parse their “Yes/No” responses.
* Compute precision, recall, F1.

Example:

```python
from sklearn.metrics import classification_report
print(classification_report(y_true, y_pred))
```

---

## 🧩 Phase 6: Analysis & Visualization

* Compare each model on the same split.
* Create bar charts:

  * F1 by model
  * F1 by comment type (`@param`, `@return`, `summary`)
* Show example cases (true positives, false positives).

---

## 🧾 Phase 7: Document Your Findings

In your report or presentation:

* Describe how you used DeepJIT (source, preprocessing, splits).
* Explain baselines & LLM setup.
* Present comparative metrics + sample cases.
* Discuss limitations (label noise, Java-only, etc.).
* Suggest future work (e.g., cross-language validation with CoDocBench).

---

Would you like me to generate a **Python notebook template** that automates these steps (loading → prompt creation → metric computation) so you can start running experiments immediately?
