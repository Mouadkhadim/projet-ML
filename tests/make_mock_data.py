"""Génère un faux fichier au même schéma que le dataset UCI.

UNIQUEMENT pour vérifier que le code tourne sans le vrai fichier.
Les résultats obtenus dessus n'ont aucune valeur.
"""
import numpy as np
import pandas as pd

from src import config as C

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({
    "ID": np.arange(1, n + 1),
    "LIMIT_BAL": rng.integers(1, 50, n) * 10000,
    "SEX": rng.integers(1, 3, n),
    "EDUCATION": rng.integers(0, 7, n),
    "MARRIAGE": rng.integers(0, 4, n),
    "AGE": rng.integers(21, 75, n),
})
for c in C.PAY_COLS:
    df[c] = rng.integers(-2, 9, n)
for c in C.BILL_COLS:
    df[c] = rng.normal(50000, 70000, n).round()
for c in C.PAYAMT_COLS:
    df[c] = rng.exponential(5000, n).round()
logit = -1.6 + 0.6 * df["PAY_0"].clip(-1, 4) - df["LIMIT_BAL"] / 300000
df["default payment next month"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

out = C.ROOT / "tests" / "mock_credit.csv"
df.to_csv(out, index=False)
print(f"{out} — taux de défaut {df['default payment next month'].mean():.3f}")
