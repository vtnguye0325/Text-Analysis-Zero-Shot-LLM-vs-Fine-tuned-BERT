## use ascend
salloc \
  --account=PCS0218 \
  --nodes=1 \
  --ntasks-per-node=1 \
  --cpus-per-task=4 \
  --gpus-per-node=1 \
  --time=01:00:00 \
  --partition=nextgen \
  --job-name=ollama-test

module load ollama/0.12.5
ollama_start
Stored in $OLLAMA_PORT and $OPEN_WEBUI_PORT
ollama_pull <model>
- gpt-oss:20b
- ollamacode:13b