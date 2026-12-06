#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON_BIN:-python}" -X utf8 -B -u scripts/run_m2_v21_cb_w02_l025_asqrt_3090.py "$@"
