#!/usr/bin/env bash
# Pipeline complet. Usage : bash run_all.sh [chemin_donnees]
# Durée indicative sur CPU portable : ~2 h 30 (la génération TabDDPM domine).
set -e
DATA="${1:-data/raw/default of credit card clients.xls}"
python -m scripts.eda                --data "$DATA"
python -m scripts.generate_synthetic --data "$DATA" --seeds ${SEEDS:-3} --steps ${STEPS:-5000} --mode cond
python -m scripts.generate_synthetic --data "$DATA" --seeds ${SEEDS:-3} --steps ${STEPS_MIN:-3000} --mode minority
python -m scripts.run_experiments    --data "$DATA" --seeds ${SEEDS:-3}
python -m scripts.evaluate_synthetic --data "$DATA"
python -m scripts.interpret          --data "$DATA" --rate 0.05
echo "Terminé. Démo : streamlit run app/app.py"
