#!/usr/bin/env bash
# PartyMimic Pipeline entry point. Usage: ./pm <prepare|preview|train|resume|stop|status|eval|export|sim2sim|package|analyze|run|snapshot|quality|replay|finetune|ftstatus|scan|refprep|contact-refine|contact-qa|doctor|list> <dance> [options]   (./pm --help; docs: README.md)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/tools/wsl_cuda_env.sh"
export PATH="$HOME/.local/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$HERE/pipeline:$HERE/src"
exec "$HERE/.venv/bin/python" -m pmpipe.cli "$@"
