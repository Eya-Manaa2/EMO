#!/usr/bin/env bash
# Relance TOUT le projet de bout en bout avec une configuration.
#   bash scripts/run_all.sh                       # configs/default.yaml
#   bash scripts/run_all.sh configs/transformer.yaml
set -euo pipefail
CFG=${1:-configs/default.yaml}
python -m pytest -q
for step in index preprocess extract cv cross interpret report; do
  python -m emo.cli "$step" --config "$CFG"
done
