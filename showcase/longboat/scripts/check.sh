#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# One command, identical locally and in CI. No model and no gate required.
set -eu
PYTHON=${PYTHON:-python3}

echo "== compile =="
"$PYTHON" -m compileall -q longboat tests examples

echo "== unit tests =="
"$PYTHON" -m unittest discover -s tests -v

echo "== ok =="
