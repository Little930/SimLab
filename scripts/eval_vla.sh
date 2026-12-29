#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
root=$(dirname "$(dirname "$(realpath "$0")")")
source "$root/activate.sh"
exec python -Bu "$root/tools/vla/eval_vla.py" "$@"
