#!/usr/bin/env bash
# Reproduce every number and figure in the report (~25 min on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
$PY scripts/01_prepare_data.py      # download + audit + leakage-aware cleaning + splits
$PY scripts/02_train_evaluate.py    # baselines, LASE-FND, ablation, significance, saves model
$PY scripts/03_leakage_study.py     # how much accuracy is leakage / shortcut
$PY scripts/04_cross_domain.py      # WELFake -> FakeNewsNet generalisation
$PY scripts/05_explain.py           # global + local explanations, figures
$PY scripts/06_cross_validation.py  # 5-fold CV mean +/- std
echo "Done. Launch the demo with:  $PY -m streamlit run app.py"
