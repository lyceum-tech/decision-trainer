#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${LYCEUM_API_KEY:?Set LYCEUM_API_KEY='lk_...' before running live benchmarks}"

TEACHER="${TEACHER:-auto}"

for EXAMPLE in customers tickets; do
  echo "=== Compiling examples/${EXAMPLE} against live /v1/systemone (teacher=${TEACHER}) ==="
  PYTHONPATH=src python3 -m decision_trainer.cli train \
    --program "examples/${EXAMPLE}/naive_program.json" \
    --dataset "examples/${EXAMPLE}/dataset.jsonl" \
    --output "examples/${EXAMPLE}/compiled_program.json" \
    --report-out "examples/${EXAMPLE}/results.json" \
    --export-dir "examples/${EXAMPLE}" \
    --teacher "${TEACHER}"
done
