#!/bin/bash
# The release measurement set on a GTX 1650 Max-Q: Qwen3.5 4B Q4_K_M, q8_0 K and V, greedy, no drafting
# (no MTP head), batch and ubatch 256 everywhere. Probe: probe/longctx.py (the llama.cpp-kvstream probe, prompt text from the fork at
# bcf1a81d6 in probe/src-bcf1a81d6). Each run logs the server, the probe JSON, the answers, and a sample every 2 s of
# GPU memory, power, SM clock, temperature, throttle reasons and the server's RSS.
# usage: measure.sh RUN...   RUN: plain spill1 spill2 stream split stream250
H=${KV_STREAM_DIR:-$HOME/kv-stream-split}
O=$H/results/gtx1650-i7-9750h; mkdir -p $O/answers $H/slots
BIN=$H/llama.cpp-adaptive-kv-streaming/build-sm75/bin/llama-server
COMMON=(-m $H/models/Qwen3.5-4B-Q4_K_M.gguf --parallel 1 --n-gpu-layers 999 --flash-attn on --fit off
        --cache-type-k q8_0 --cache-type-v q8_0 --no-mmproj --spec-type none -b 256 -ub 256 --port 8099)
STREAM=(--shared-device-memory-mib 896)
export PROBE_SRC=$H/probe/src-bcf1a81d6 ANSWER_DIR=$O/answers
say() { echo "[$(date +%F\ %T)] $*"; }
post() { curl -s -m 1200 -H 'Content-Type: application/json' -d "$2" "http://127.0.0.1:8099$1"; }

start() {  # name ctx [args...]: env for the server comes from the caller
  NAME=$1; local ctx=$2; shift 2
  "$BIN" "${COMMON[@]}" --ctx-size $ctx --slot-save-path $H/slots "$@" > $O/server-$NAME.log 2>&1 &
  PID=$!
  ( echo "time,gpu_mem_mib,power_w,sm_mhz,temp_c,throttle,server_rss_mib,ram_used_mib"
    while kill -0 $PID 2>/dev/null; do
      g=$(nvidia-smi --query-gpu=memory.used,power.draw,clocks.sm,temperature.gpu,clocks_throttle_reasons.active \
          --format=csv,noheader,nounits | tr -d ' ')
      r=$(( $(ps -o rss= -p $PID 2>/dev/null || echo 0) / 1024 ))
      echo "$(date +%T),$g,$r,$(free -m | awk '/^Mem:/{print $3}')"; sleep 2
    done ) > $O/samples-$NAME.csv &
  for i in $(seq 300); do
    curl -s -m2 localhost:8099/health | grep -q ok && { say "$NAME up: $(tail -1 $O/samples-$NAME.csv)"; return 0; }
    kill -0 $PID 2>/dev/null || break; sleep 2
  done
  say "$NAME: server did not start"; grep -E ' E ' $O/server-$NAME.log | tail -3; kill $PID 2>/dev/null; wait $PID 2>/dev/null; return 1
}
stop() { kill $PID; wait $PID 2>/dev/null; sleep 3; }
probe() {  # depth label [timeout_s]
  timeout ${3:-14400} python3 -I -u $H/probe/longctx.py 8099 $1 $2 >> $O/$NAME.jsonl || say "$2: no answer (timeout ${3:-14400} s or error)"
  tail -1 $O/$NAME.jsonl | sed -E 's/, "answer_start".*/}/'
}

for RUN in "$@"; do case $RUN in
plain)   # stock attention, whole cache on the GPU, the largest window that loads with q8_0 V
  for ctx in 49152 45056 40960; do start plain $ctx && break; done || continue
  for d in 8000 32000 $((ctx-1000)); do probe $d plain@$d; done; stop ;;
spill1)  # cache in RAM, attention on the CPU
  start spill1 131072 --no-kv-offload || continue
  for d in 32000 64000 125000; do probe $d nkvo@$d 7200; done; stop ;;
spill2)  # no stream, the driver pages GPU memory to RAM; 30 minutes per request
  export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1; start spill2 131072; ok=$?; unset GGML_CUDA_ENABLE_UNIFIED_MEMORY
  [ $ok = 0 ] || continue
  for d in 64000 125000; do probe $d unified@$d 1800; done; stop ;;
stream)  # the fork's streaming; saves the 64K and 125K slots for the split runs
  start stream 131072 "${STREAM[@]}" || continue
  for d in 8000 32000 64000 125000; do
    probe $d stream@$d
    case $d in 64000|125000) say "saved: $(post '/slots/0?action=save' "{\"filename\": \"probe-$d.bin\"}" | cut -c1-120)";; esac
  done; stop ;;
split)   # no split (the stream run), auto, and the ceiling (CPU part skipped, output wrong); slot restored, prompt reused
  for mode in auto noop; do for d in 64000 125000; do
    [ -s $H/slots/probe-$d.bin ] || { say "no slot for $d: run stream first"; continue; }
    unset LLAMA_KV_SPLIT_NOOP
    if [ $mode = noop ]; then export LLAMA_KV_SPLIT=0.5 LLAMA_KV_SPLIT_NOOP=1; else export LLAMA_KV_SPLIT=auto; fi
    export LLAMA_KV_SPLIT_THREADS=6 LLAMA_KV_SPLIT_DEBUG=1
    start split-$mode-$d 131072 "${STREAM[@]}"; ok=$?
    unset LLAMA_KV_SPLIT LLAMA_KV_SPLIT_NOOP LLAMA_KV_SPLIT_THREADS LLAMA_KV_SPLIT_DEBUG
    [ $ok = 0 ] || continue
    say "restored: $(post '/slots/0?action=restore' "{\"filename\": \"probe-$d.bin\"}" | cut -c1-120)"
    probe $d split-$mode@$d; stop
  done; done ;;
stream250)  # the deepest: 250K in a 262,144 window
  start stream250 262144 "${STREAM[@]}" || continue
  probe 250000 stream@250000; stop ;;
esac; done
say "MEASURE DONE: $*"
