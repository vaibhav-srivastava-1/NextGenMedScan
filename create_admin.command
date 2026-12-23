#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ] && [ -f create_admin.py ]; then
  .venv/bin/python create_admin.py
else
  echo "Run start.command first, and make sure create_admin.py is in this folder."
fi
read -r -p "Press Enter to close."
