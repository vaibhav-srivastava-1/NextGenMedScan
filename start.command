#!/bin/bash
cd "$(dirname "$0")" || exit 1
URL="https://github.com/vaibhav-srivastava-1/NextGenMedScan/releases/latest/download/models.zip"
fail() { echo "$1"; read -r -p "Press Enter to close."; exit 1; }
PY=.venv/bin/python

if ! cmp -s requirements.txt .venv/installed.txt || ! "$PY" -c "" 2>/dev/null; then
  echo "First-time setup. This needs internet and can take 10 minutes or more."
  BASE=$(command -v python3.10 || true)
  [ -z "$BASE" ] && fail "Install Python 3.10.11 (macOS installer) from python.org, then run this again."
  rm -rf .venv
  "$BASE" -m venv .venv || fail "Could not create the environment."
  "$PY" -m pip install --upgrade pip
  REQ=requirements.txt
  if [ "$(uname -m)" = "arm64" ]; then
    # Apple chips use the Mac build of TensorFlow
    sed 's/^tensorflow==2.12.1/tensorflow-macos==2.12.0/' requirements.txt > .venv/requirements-mac.txt
    REQ=.venv/requirements-mac.txt
  fi
  "$PY" -m pip install -r "$REQ" || fail "Setup failed. Take a screenshot of the error above."
  cp requirements.txt .venv/installed.txt
fi

mkdir -p models instance
if [ ! -f models/resnet50_cxr.keras ] || [ ! -f models/pneumonia_resnet50.keras ]; then
  if [ ! -f models.zip ]; then
    echo "Downloading the models..."
    curl -L -f -o models.part "$URL" && mv models.part models.zip
  fi
  [ -f models.zip ] || fail "Could not download the models."
  # tar handles the Windows-made ZIP correctly
  tar -xf models.zip -C models && rm models.zip || { rm -f models.zip; fail "models.zip is broken. Run again."; }
fi

[ -s instance/secret.txt ] || "$PY" -c "import secrets; print(secrets.token_hex(32))" > instance/secret.txt
export SECRET_KEY="$(cat instance/secret.txt)"
echo "Starting. Keep this window open."
( for i in $(seq 120); do curl -s -o /dev/null http://127.0.0.1:5001 && { open http://127.0.0.1:5001; break; }; sleep 1; done ) &
"$PY" -m waitress --listen=127.0.0.1:5001 wsgi:app
fail "The app stopped."
