#!/bin/bash
# Split attention smoke test: same prompt with and without LLAMA_KV_SPLIT, greedy; compare answers.
# usage: [LLAMA_KV_SPLIT_VERIFY=1] split-smoke.sh CTX ARENA_MIB PROMPT_TOKENS LABEL [FRAC|off] [THREADS]
H=${KV_STREAM_DIR:-$HOME/kv-stream-split}
CTX=$1 ARENA=$2 N=$3 LABEL=$4 FRAC=${5:-off} THREADS=${6:-8}
if [ "$FRAC" != off ]; then export LLAMA_KV_SPLIT=$FRAC LLAMA_KV_SPLIT_THREADS=$THREADS LLAMA_KV_SPLIT_DEBUG=1; fi
$H/llama.cpp-adaptive-kv-streaming/build-sm75/bin/llama-server -m $H/models/Qwen3.5-4B-Q4_K_M.gguf \
  --ctx-size $CTX --parallel 1 --n-gpu-layers 999 --flash-attn on --fit off --cache-type-k q8_0 --cache-type-v q4_0 \
  --no-mmproj -b 256 -ub 256 --shared-device-memory-mib $ARENA --port 8098 > $H/runs/split-$LABEL.log 2>&1 &
PID=$!
for i in $(seq 120); do curl -s -m2 localhost:8098/health | grep -q ok && break; kill -0 $PID 2>/dev/null || { echo "server died"; tail -5 $H/runs/split-$LABEL.log; exit 1; }; sleep 2; done
python3 -I -u $H/longctx.py 8098 $LABEL $H/runs/split.jsonl $N
kill $PID; wait $PID 2>/dev/null
grep -E 'split attention|split:|split verify' $H/runs/split-$LABEL.log | tail -4
