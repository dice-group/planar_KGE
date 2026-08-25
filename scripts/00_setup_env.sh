#!/usr/bin/env bash
# One-time environment setup on a fresh server.
set -euo pipefail
cd "$(dirname "$0")/.."

python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo
echo "Setup complete. Sanity-check with:"
echo "  .venv/bin/python main.py list"
