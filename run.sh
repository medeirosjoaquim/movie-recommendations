#!/usr/bin/env bash
set -e
source .venv/bin/activate
streamlit run app/ui_streamlit.py --server.fileWatcherType none "$@"
