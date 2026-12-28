#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
uv run --no-project --isolated --with . --with-requirements docs/requirements.txt \
    python -m sphinx -E -W --keep-going -b html -d docs/build/doctrees docs docs/html
