#!/usr/bin/env bash
set -eo pipefail
exec bash "$(dirname "$0")/robotwin.sh" mass_com "$@"
