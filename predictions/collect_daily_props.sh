#!/bin/bash
# Collect NBA player props from Sports Game Odds API
# Runs daily before games start. Caches lines for backtesting.
# Needs SGO_API_KEY in the environment or in .env (see .env.example).

cd "$(dirname "$0")" || exit 1
mkdir -p cache/sgo

echo "[$(date)] Starting SGO props collection..."
"${PYTHON:-python3}" sgo_client.py --cache >> cache/sgo/collection.log 2>&1
echo "[$(date)] Done." >> cache/sgo/collection.log
