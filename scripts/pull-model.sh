#!/bin/bash
# Startup script - pulls the translategemma model if not already present
set -e

echo "=== Waiting for Ollama to be ready ==="
until curl -s http://ollama:11434/api/tags > /dev/null 2>&1; do
    echo "Waiting for Ollama..."
    sleep 2
done

echo "=== Pulling translategemma:12b model ==="
curl -s http://ollama:11434/api/pull -d '{"name": "translategemma:12b"}' | while read -r line; do
    echo "$line"
done

echo "=== Model ready ==="
