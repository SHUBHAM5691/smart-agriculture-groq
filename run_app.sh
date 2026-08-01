#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
python -m streamlit run app.py --server.headless true --server.port 8503
