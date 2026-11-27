"""Configuration centrale du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "results"

RAW_FILE = DATA_RAW / "default of credit card clients.xls"

SEED = 42
TARGET = "default"

# Variables catégorielles (nominales)
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
# Statuts de remboursement (-2..8) : ordinaux, gardés en numérique
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
NUM_COLS = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS

# Split train / val / test (stratifié)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Taux de défaut ciblés dans le TRAIN pour simuler un déséquilibre croissant
# (None = distribution naturelle, ~22 %)
IMBALANCE_LEVELS = [None, 0.10, 0.05, 0.02]

# Typage des variables POUR TabDDPM uniquement.
# Les statuts PAY_x (11 valeurs discrètes très concentrées) sont modélisés par la
# diffusion multinomiale (catégorielle) plutôt que gaussienne : test sur seed 42,
# taux naturel -> KS(PAY_0) 0.156 en numérique contre 0.060 en catégoriel.
DIFF_NUM_COLS = [c for c in NUM_COLS if c not in PAY_COLS]
DIFF_CAT_COLS = CAT_COLS + PAY_COLS
