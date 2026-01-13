#!/bin/bash
#SBATCH --job-name=modernbert-1M
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --account=PCS0218
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err


# Paths
WORKDIR="$SLURM_SUBMIT_DIR"
IMAGE="$HOME/containers/modernbert_train.sif"
OUTDIR="$SLURM_SUBMIT_DIR/outputs"
HF_CACHE="$WORKDIR/hf_cache"

# Environment
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false
mkdir -p log "$OUTDIR" "$HF_CACHE"

echo "Working directory: $WORKDIR"
echo "Output directory:  $OUTDIR"


srun apptainer exec --nv --cleanenv \
  --bind "$WORKDIR":/workspace \
  --bind "$OUTDIR":/workspace/outputs \
  --bind "$HF_CACHE":/hf_cache \
  "$IMAGE" bash -lc '
    set -e
    export HF_HOME=/hf_cache
    export TRANSFORMERS_CACHE=/hf_cache
    export TORCH_COMPILE_DISABLE=1
    cd /workspace

    echo "Installing requirements..."
    pip install -U pip
    pip install -U -r requirements.txt

    echo "🚀 Running ModernBERT fine-tuning..."
    python main.py \
        --text_col bert_input_processed \
        --label_col distinct_ind \
        --max_len 256 \
        --batch_size 16 \
        --epochs 2 \
        --lr 5e-6 \
        --outdir /workspace/outputs/modernbert_finetuned_${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)

    echo "✅ Job completed successfully!"
    echo "Model + tokenizer saved to /workspace/outputs/modernbert_finetuned_${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)"
  '