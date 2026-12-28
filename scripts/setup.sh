#!/usr/bin/env sh
# Install Yet Another Portfolio into ./.venv and run the setup wizard.
set -eu
cd "$(dirname "$0")/.."

python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || {
    echo "Python 3.12 or newer is needed." >&2
    exit 1
}
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip "poetry>=2"
VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH" .venv/bin/poetry install --only main
# Only the browser downloads need it; skip with YAP_NO_BROWSER=1.
[ -n "${YAP_NO_BROWSER:-}" ] || .venv/bin/python -m playwright install chromium

.venv/bin/python -m yap.core.cli setup
.venv/bin/python -m yap.core.cli init-db
echo "Start the app with: .venv/bin/python -m streamlit run yap/app.py"
