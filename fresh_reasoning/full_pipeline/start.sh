#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -eq 0 ]]; then set -- all; fi
exec python3 -m fresh_reasoning.full_pipeline.submit "$@"
