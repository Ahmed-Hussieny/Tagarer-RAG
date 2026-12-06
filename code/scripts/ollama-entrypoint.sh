#!/bin/sh
# Start Ollama first, then pull the models Tagarer needs in the background.
# This keeps the server healthy (healthcheck: `ollama list`) during pulls.
# EMBEDDING_MODEL = nomic-embed-text (768-dim) — see app/core/nlp.py
# DEFAULT_LLM_MODEL = qwen2.5:1.5b-instruct — see app/core/rag.py
set -e

echo "=== Starting Ollama server ==="
ollama serve &

# wait for the server socket, then pull models (idempotent — resume safe)
for i in $(seq 1 30); do
  if ollama list >/dev/null 2>&1; then break; fi
  sleep 2
done

echo "=== Pulling models ==="
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b-instruct
echo "=== Models ready ==="

# keep the container alive (ollama serve is backgrounded)
wait
