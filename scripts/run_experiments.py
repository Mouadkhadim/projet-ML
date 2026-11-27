"""Expérience principale : méthodes de rééquilibrage x modèles x niveaux de déséquilibre.

Protocole (sans fuite) :
  1. split train / val / test sur les données brutes nettoyées
  2. déséquilibre simulé sur le TRAIN seulement
  3. rééquilibrage sur le TRAIN seulement (TabDDPM : données pré-générées)
  4. prétraitement (scaler, one-hot) appris sur le TRAIN rééquilibré
  5. seuil choisi sur la VAL, métriques finales sur le TEST
  6. moyenne et écart-type sur plusieurs seeds

Usage : python -m scripts.run_experiments [--data chemin] [--seeds 3] [--methods none smote ...]
"""
import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from scripts.generate_synthetic import synth_path
from src import config as C
from src.data import clean, load_raw, make_imbalanced, split
from src.evaluate import best_threshold, compute_metrics
from src.models import get_models
from src.preprocess import make_preprocessor
from src.resampling import METHODS, resample

warnings.filterwarnings("ignore")
METHOD_LABELS = {"none": "Aucun", "weights": "Pondération", "ros": "Sur-éch. aléatoire",
                 "smote": "SMOTE-NC", "tabddpm": "TabDDPM (conditionnel)",
                 "tabddpm_min": "TabDDPM (défauts seuls)"}


def run(path, n_seeds, methods):
    df = clean(load_raw(path))
    feats = C.NUM_COLS + C.CAT_COLS
    rows = []
    for seed in range(C.SEED, C.SEED + n_seeds):
        train, val, test = split(df, seed=seed)
        for level in C.IMBALANCE_LEVELS:
            tr = make_imbalanced(train, level, seed=seed)
            for method in methods:
                synth = None
                if method.startswith("tabddpm"):
                    sp = synth_path(seed, level, "cond" if method == "tabddpm" else "minority")
                    if not sp.exists():
                        print(f"[skip] {sp.name} absent -> lancer scripts.generate_synthetic")
                        continue
                    synth = pd.read_csv(sp)
                X_tr, y_tr, w = resample(tr[feats], tr[C.TARGET], method, synth=synth, seed=seed)
                for name, model in get_models().items():
                    if name == "dummy" and method != "none":
                        continue
                    pipe = Pipeline([("prep", make_preprocessor()), ("clf", clone(model))])
                    pipe.fit(X_tr, y_tr, **({"clf__sample_weight": w} if w is not None else {}))
                    thr = best_threshold(val[C.TARGET], pipe.predict_proba(val[feats])[:, 1])
                    m = compute_metrics(test[C.TARGET], pipe.predict_proba(test[feats])[:, 1], thr)
                    rows.append({"seed": seed, "train_default_rate": round(tr[C.TARGET].mean(), 2),
                                 "method": method, "model": name, **m})
                print(f"seed={seed} taux={tr[C.TARGET].mean():.2f} {method:8s} "
                      + " ".join(f"{r['model']}={r['pr_auc']:.3f}" for r in rows[-4:]
                                 if r["method"] == method))

    res = pd.DataFrame(rows)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS / "experiments_raw.csv", index=False)
    metrics = ["pr_auc", "roc_auc", "f1", "recall", "precision", "brier"]
    summary = res.groupby(["train_default_rate", "method", "model"])[metrics].agg(["mean", "std"]).round(3)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(C.RESULTS / "experiments_summary.csv")
    plot(res)
    pd.set_option("display.width", 200)
    print("\nPR-AUC moyenne (test) :")
    print(res.pivot_table(index=["model", "method"], columns="train_default_rate",
                          values="pr_auc", aggfunc="mean").round(3).to_string())


def plot(res):
    """PR-AUC en fonction du taux de défaut dans le train, une courbe par méthode."""
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    models = [m for m in ["logreg", "lightgbm", "xgboost"] if m in res["model"].unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True)
    axes = [axes] if len(models) == 1 else axes
    for ax, model in zip(axes, models):
        sub = res[res["model"] == model]
        for method in [m for m in METHODS if m in sub["method"].unique()]:
            g = sub[sub["method"] == method].groupby("train_default_rate")["pr_auc"]
            mean, std = g.mean(), g.std().fillna(0)
            ax.errorbar(mean.index, mean.values, yerr=std.values, marker="o", capsize=3,
                        label=METHOD_LABELS[method], lw=2.5 if method.startswith("tabddpm") else 1.5)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(sorted(sub["train_default_rate"].unique()))
        ax.set_xticklabels([f"{x:.0%}" for x in sorted(sub["train_default_rate"].unique())])
        ax.set_title(model); ax.set_xlabel("Taux de défaut dans le train")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PR-AUC (test)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIGURES / "10_pr_auc_vs_desequilibre.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=METHODS)
    a = p.parse_args()
    run(a.data, a.seeds, a.methods)
