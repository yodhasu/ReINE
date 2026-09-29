#!/usr/bin/env bash
# =============================================================================
# run_ablation.sh — batch runner for ReINE ablation runs
# -----------------------------------------------------------------------------
# Each line in CONFIGS is a path to an ablation_config.yaml variant.
# Runs them sequentially via scripts/ablate.py.
#
# Usage:
#   ./run_ablation.sh                    # runs ./ablation_config.yaml
#   ./run_ablation.sh configs/variant2.yaml configs/variant3.yaml
#   DRY=1 ./run_ablation.sh              # dry-run all variants (plan only)
# =============================================================================
set -euo pipefail

WORKSPACE="$(cd "$(dirname "$0")" && pwd)"
cd "$WORKSPACE"
PY="./.venv/Scripts/python.exe"
ABLATE="scripts/ablate.py"

# configs to run — CLI args, or default to ablation_config.yaml
CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
    CONFIGS=("ablation_config.yaml")
fi

DRY_FLAG=""
if [ "${DRY:-0}" = "1" ]; then
    DRY_FLAG="--dry-run"
fi

# strip PYTHONPATH (Hermes-inherited poison)
export -u PYTHONPATH 2>/dev/null || true
unset PYTHONPATH

echo "============================================================"
echo " ReINE ablation batch"
echo " workspace: $WORKSPACE"
echo " configs:   ${CONFIGS[*]}"
echo " dry-run:   ${DRY:-0}"
echo "============================================================"

i=0
for cfg in "${CONFIGS[@]}"; do
    i=$((i + 1))
    if [ ! -f "$cfg" ]; then
        echo "[$i] SKIP (not found): $cfg"
        continue
    fi
    echo ""
    echo "[$i/$((${#CONFIGS[@]}))] running: $cfg"
    echo "------------------------------------------------------------"
    "$PY" "$ABLATE" --config "$cfg" $DRY_FLAG
done

echo ""
echo "============================================================"
echo " batch complete — $((${#CONFIGS[@]})) config(s) processed"
echo " runs dir: $WORKSPACE/runs"
echo "============================================================"
ls -1d runs/run-* 2>/dev/null | tail -20 || echo "(no runs yet)"
