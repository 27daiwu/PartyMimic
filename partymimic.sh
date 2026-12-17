#!/usr/bin/env bash
# PartyMimic V2.1 one-click: native Video2Robot NPZ -> QA -> train -> select -> ONNX -> Sim2Sim -> C++ deploy package.  ./partymimic.sh --help ; docs: README.md
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$HERE/pipeline:$HERE/src"
exec "$HERE/.venv/bin/python" -m pmpipe.oneclick "$@"
