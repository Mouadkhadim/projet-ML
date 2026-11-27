"""Analyse exploratoire, faite sur le TRAIN uniquement (pas de regard sur le test).

Usage : python -m scripts.eda [--data chemin]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src.data import clean, load_raw, split


def main(path):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw(path))
    train, val, test = split(df)

    print(f"Taille totale : {len(df)} lignes, {df.shape[1] - 1} variables")
    print(f"Train / val / test : {len(train)} / {len(val)} / {len(test)}")
    print(f"Taux de défaut (train) : {train[C.TARGET].mean():.3f}")
    print(f"Valeurs manquantes : {int(df.isna().sum().sum())}")
    print("\nStatistiques descriptives (train) :")
    print(train[C.NUM_COLS].describe().T.round(1).to_string())

    # 1. Répartition de la cible
    fig, ax = plt.subplots(figsize=(4, 3))
    train[C.TARGET].value_counts().sort_index().plot.bar(ax=ax, color=["#4C72B0", "#C44E52"])
    ax.set_xticklabels(["Non-défaut", "Défaut"], rotation=0)
    ax.set_title("Répartition de la cible (train)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "01_cible.png", dpi=150); plt.close(fig)

    # 2. Taux de défaut par variable catégorielle et par statut PAY_0
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, col in zip(axes, C.CAT_COLS + ["PAY_0"]):
        train.groupby(col)[C.TARGET].mean().plot.bar(ax=ax, color="#C44E52")
        ax.set_title(f"Taux de défaut par {col}"); ax.set_ylabel("")
    fig.tight_layout(); fig.savefig(C.FIGURES / "02_taux_defaut_cat.png", dpi=150); plt.close(fig)

    # 3. Distributions de quelques variables numériques par classe
    cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, col in zip(axes, cols):
        for k, color in [(0, "#4C72B0"), (1, "#C44E52")]:
            ax.hist(train.loc[train[C.TARGET] == k, col], bins=40, alpha=0.5,
                    density=True, color=color, label=["Non-défaut", "Défaut"][k])
        ax.set_title(col)
    axes[0].legend()
    fig.tight_layout(); fig.savefig(C.FIGURES / "03_distributions.png", dpi=150); plt.close(fig)

    # 4. Corrélations
    corr = train[C.NUM_COLS + [C.TARGET]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im); ax.set_title("Matrice de corrélation (train)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "04_correlations.png", dpi=150); plt.close(fig)

    print("\nCorrélation avec la cible (top 8) :")
    print(corr[C.TARGET].drop(C.TARGET).abs().sort_values(ascending=False).head(8).round(3).to_string())
    print(f"\nFigures enregistrées dans {C.FIGURES}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    main(p.parse_args().data)
