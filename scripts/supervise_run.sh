#!/usr/bin/env bash
# Resume-safe supervisor: restarts `toolgap run` if it dies or makes no progress.
# usage: supervise_run.sh <model> <expected_rows> [dtype] [threads] [stall_seconds]
set -u
MODEL=$1; EXPECT=$2; DTYPE=${3:-bfloat16}; THREADS=${4:-4}; STALL=${5:-600}
OUT="results/${MODEL//\//__}/generations.jsonl"
mkdir -p "$(dirname "$OUT")"; touch "$OUT"
while [ "$(wc -l < "$OUT")" -lt "$EXPECT" ]; do
  echo "[$(date +%T)] start attempt, rows=$(wc -l < "$OUT")"
  toolgap run --model "$MODEL" --dtype "$DTYPE" --threads "$THREADS" &
  PID=$!; LAST=$(date +%s); ROWS=$(wc -l < "$OUT")
  while kill -0 $PID 2>/dev/null; do
    sleep 20
    NOW=$(wc -l < "$OUT")
    if [ "$NOW" -gt "$ROWS" ]; then ROWS=$NOW; LAST=$(date +%s); fi
    if [ $(( $(date +%s) - LAST )) -gt "$STALL" ]; then
      echo "[$(date +%T)] stalled >${STALL}s at rows=$ROWS, killing"; kill $PID; sleep 3; break
    fi
  done
  wait $PID 2>/dev/null
done
echo "[$(date +%T)] done rows=$(wc -l < "$OUT")"
