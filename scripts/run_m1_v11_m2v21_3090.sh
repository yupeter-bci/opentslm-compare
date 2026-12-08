#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON_BIN:-python}" -X utf8 -B -u scripts/run_m1_v11_m2v21_3090.py "$@"
