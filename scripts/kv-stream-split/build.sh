#!/bin/bash
# Build for sm_75 (GTX 1650 Max-Q). Configured with -DGGML_CUDA_KV_STREAM_D512=OFF (local patch): the six head-512
# kv-stream-mma-runtime units need more than 24 GB of RAM each in cicc and are only used by Gemma 4.
set -e
B=${KV_STREAM_DIR:-$HOME/kv-stream-split}/llama.cpp-adaptive-kv-streaming/build-sm75
echo "== $(date +%T) build, 3 jobs"
cmake --build "$B" --target llama-server llama-bench test-cuda-compiled-features test-kv-stream-model --parallel 3
echo "== $(date +%T) BUILD OK"
