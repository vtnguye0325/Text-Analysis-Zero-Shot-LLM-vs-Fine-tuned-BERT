# Can Modern LLMs Detect Code–Comment Drift?

**An Empirical Benchmark Against DeepJIT Models**

This repository contains the implementation and experimental results for our empirical study comparing zero-shot Large Language Models (LLMs) with fine-tuned transformer models for code-comment drift detection on the DeepJIT dataset.

**Authors:** Vy Nguyen, Mohammed Shakeel Shaik  
**Institution:** Department of Computer Science, Bowling Green State University

## Abstract

Code documentation drift—the semantic inconsistency between source code and its natural-language comments—is a significant challenge in software maintenance. This study conducts an empirical evaluation comparing fine-tuned RoBERTa models against zero-shot LLMs (GPT-OSS and DeepSeek-Coder-V2) for detecting comment-code inconsistencies in the DeepJIT dataset.

**Key Finding:** Fine-tuned RoBERTa significantly outperforms zero-shot LLMs, achieving 89.9% accuracy and 88.8% F1-score, while zero-shot LLMs struggle with subtle semantic mismatches that require fine-grained understanding of code behavior.

## Overview

This project evaluates multiple approaches for binary classification of code-comment consistency:

- **Fine-tuned RoBERTa** (125M parameters): Supervised fine-tuning on DeepJIT dataset pairs
- **Zero-shot RoBERTa**: Using pre-trained RoBERTa embeddings with cosine similarity metrics
- **Zero-shot LLMs via Ollama**:
  - **GPT-OSS:20B**: OpenAI's open-weight model with mixture-of-experts architecture
  - **DeepSeek-Coder-V2:16B**: Code-specialized open-source model

## Dataset

The project uses the **DeepJIT inconsistency dataset**, derived from the original DeepJIT dataset for just-in-time defect prediction. The dataset focuses on method-level Java code and JavaDoc comments, organized into three slices corresponding to common documentation elements:

- **Summary**: Natural-language descriptions at the beginning of JavaDoc blocks
- **@return**: Documentation specifying return values and postconditions
- **@param**: Annotations describing method parameters (available but not fully evaluated in this study)

Each dataset file (`train.json`, `valid.json`, `test.json`) is structured as a JSON list where each element contains:

- **`label`** – Binary drift label (1 = inconsistent, 0 = consistent)
- **`old_code_raw` / `new_code_raw`** – Code before and after the commit
- **`old_comment_raw` / `new_comment_raw`** – Comment before and after the commit
- **`comment_type`** – Comment type (`@return`, `@param`, `summary`)
- **`id`** – Unique identifier for each example

### Dataset Structure

```
data/
├── Return/
│   ├── train.json
│   ├── valid.json
│   └── test.json
└── Summary/
    ├── train.json
    ├── valid.json
    └── test.json
```

## Results

### Quantitative Performance

Average performance metrics on the DeepJIT test set (Return + Summary slices):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| **Fine-tuned RoBERTa** | **0.899** | **0.997** | **0.800** | **0.888** | **0.929** |
| GPT-OSS:20B | 0.680 | 0.726 | 0.580 | 0.644 | 0.72 |
| DeepSeek-Coder-V2:16B | 0.559 | 0.550 | 0.671 | 0.598 | 0.61 |

### Key Findings

1. **Fine-tuned models outperform zero-shot LLMs** by more than a factor of two in F1-score
2. **Zero-shot LLMs struggle with subtle semantic differences**, often failing to detect minor logical changes, altered conditions, or changed method calls
3. **Fine-tuned RoBERTa demonstrates high precision (99.7%)**, successfully capturing fine-grained semantic differences
4. **Zero-shot LLMs show performance near random classification** for subtle drift cases, relying more on lexical similarity than behavioral similarity

## Setup

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for fine-tuning and LLM inference)
- Access to OSC Ascend system (for Ollama-based experiments) or local Ollama setup

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Text-Analysis-Zero-Shot-LLM-vs-Fine-tuned-BERT
```

2. Install dependencies:
```bash
pip install -r src/requirements.txt
```

3. For LLM evaluation (Ollama):
   - Install and configure Ollama (version 0.12.5 or compatible)
   - Pull required models:
     ```bash
     ollama pull gpt-oss:20b
     ollama pull deepseek-coder:16b
     ```
   - See `src/deep-seek/README.md` for detailed Ollama setup instructions

## Project Structure

```
.
├── data/                    # DeepJIT dataset
│   ├── Return/             # @return comment slice
│   └── Summary/            # Summary comment slice
├── src/
│   ├── finetune-roberta/   # Fine-tuned RoBERTa experiments
│   ├── zero-shot-roberta/  # Zero-shot RoBERTa experiments
│   ├── deep-seek/          # DeepSeek-Coder-V2 LLM experiments
│   ├── gpt-oss/            # GPT-OSS LLM experiments
│   └── requirements.txt    # Python dependencies
├── fine_tune_checkpoint/   # Saved model checkpoints
├── report/
│   └── paper.pdf           # Research paper
└── phase.md                # Detailed project phases and methodology
```

## Experiments

### 1. Fine-tuned RoBERTa

Fine-tunes `roberta-base` (125M parameters) on the DeepJIT dataset for binary sequence classification. The model processes code-comment pairs jointly with a maximum sequence length of 512 tokens.

**Training Configuration:**
- Optimizer: AdamW with learning rate 2×10⁻⁵
- Scheduler: Linear decay with 10% warmup ratio
- Batch size: 8-16 (depending on GPU availability)
- Epochs: 2

```bash
cd src/finetune-roberta
python fine_tune_roberta.py
```

**Evaluation:**
```bash
python eval_fine_tune_roberta.py
```

### 2. Zero-shot RoBERTa

Uses pre-trained RoBERTa embeddings to compute cosine similarity between code and comment representations, with threshold-based classification.

```bash
cd src/zero-shot-roberta
python zero-shot-roberta.py
```

### 3. Zero-shot LLMs

#### DeepSeek-Coder-V2:16B

Code-specialized model evaluated via Ollama framework.

```bash
cd src/deep-seek
python deepseek.py
```

#### GPT-OSS:20B

Open-weight general-purpose model evaluated via Ollama framework.

```bash
cd src/gpt-oss
python gpt-oss.py
```

**Note**: Both LLM experiments require Ollama server to be running. All experiments use standardized prompts that ask models to determine whether the old comment and updated code are inconsistent. See `src/deep-seek/README.md` for detailed setup instructions.

## Evaluation

All experiments output comprehensive classification metrics including:
- Accuracy, Precision, Recall, F1-score
- ROC-AUC scores
- Classification reports (via `sklearn.metrics.classification_report`)

Results are saved in respective `results/` directories within each experiment folder:
- `src/finetune-roberta/roberta_return_test_preds.csv`
- `src/zero-shot-roberta/roberta_return_test_similarity.csv`
- `src/deep-seek/results/`
- `src/gpt-oss/results/`

## Methodology

For detailed information about the experimental methodology, data preparation, and analysis, see:
- **[phase.md](phase.md)** - Detailed project phases and implementation steps
- **[report/paper.pdf](report/paper.pdf)** - Full research paper with comprehensive methodology and results

The project follows these main phases:
1. **Environment Setup** - Configuring Ollama, datasets, and dependencies
2. **Data Inspection** - Understanding DeepJIT dataset structure and characteristics
3. **Data Preparation** - Formatting data for LLM evaluation and model training
4. **Experiment Execution** - Running fine-tuned and zero-shot models
5. **Analysis & Visualization** - Comparing results across models and error analysis
6. **Documentation** - Reporting findings, limitations, and future work

## Key Observations

Based on our empirical evaluation:

1. **Zero-shot LLMs struggle in localized contexts** - Method-level inputs with limited context code pose challenges, as models focus more on broad context than accurate code-comment mapping
2. **Fine-grained drift detection remains difficult** - Even supervised models miss cases involving subtle changes in side effects or edge cases not explicitly stated in comments
3. **Domain-specific fine-tuning is essential** - Models trained on paired code-comment data capture distributional qualities that enable detection of lexically similar but semantically different pairs
4. **High-level reasoning vs. fine-grained detection** - While LLMs excel at high-level code reasoning, fine-grained drift detection benefits from supervised training on domain-specific data

## Citation

If you use this code or reference our findings, please cite:

```bibtex
@article{nguyen2025llms,
  title={Can Modern LLMs Detect Code–Comment Drift? An Empirical Benchmark Against DeepJIT Models},
  author={Nguyen, Vy and Shaik, Mohammed Shakeel},
  journal={[Journal/Conference]},
  year={2025},
  institution={Bowling Green State University}
}
```

If you use the DeepJIT dataset, please also cite the original DeepJIT paper and the inconsistency detection transformation work.

## License

[Add your license information here]

## Contact

- **Vy Nguyen**: vtnguye@bgsu.edu
