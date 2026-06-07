#!/usr/bin/env bash
set -euo pipefail

if [ ! -d /workspace/repo/.git ]; then
  echo "[info] clone your target repo into /workspace/repo before evaluation"
fi

python3 -m pip install -U pip setuptools wheel
if [ -f /workspace/repo/requirements.txt ]; then
  python3 -m pip install -r /workspace/repo/requirements.txt || true
fi

echo "[done] base environment bootstrap completed"
