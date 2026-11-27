"""Qualité des données synthétiques : SMOTE-NC vs TabDDPM (seed de référence).

Pour chaque niveau de déséquilibre, on compare les "défauts" synthétiques aux
défauts RÉELS de la validation (jamais vus par les générateurs) :

  Fidélité
  - KS moyen        : écart de distribution, variables numériques (0 = identique)
  - TVD moyen       : écart de distribution, variables catégorielles (0 = identique)
  - Écart corrél.   : écart absolu moyen entre matrices de corrélation
  - AUC détection   : un classifieur essaie de distinguer réel / synthétique
                      (0.5 = indiscernable, 1 = trivialement distinguable)
  Signal de classe
  - Score oracle    : score moyen donné aux lignes synthétiques par un LightGBM
                      entraîné sur le train réel complet. Proche de celui des vrais
                      défauts = les lignes "ressemblent" bien à des défauts.
  Mémorisation / confidentialité
  - DCR             : distance de chaque ligne synthétique au défaut d'entraînement
                      le plus proche. Comparée à la DCR des vrais défauts de validation :
                      ratio << 1 => le générateur recopie ses données d'entraînement.

Usage : python -m scripts.evaluate_synthetic [--data chemin]
"""
import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors

from scripts.generate_synthetic import synth_path
from src import config as C
from src.data import clean, load_raw, make_imbalanced, split
from src.preprocess import make_preprocessor
from src.resampling import resample

warnings.filterwarnings("ignore")
FEATS = C.NUM_COLS + C.CAT_COLS


def fidelity(real: pd.DataFrame, synth: pd.DataFrame, train_pos: pd.DataFrame, seed=C.SEED):
    ks = np.mean([ks_2samp(real[c], synth[c]).statistic for c in C.NUM_COLS])
    tvd = np.mean([
        0.5 * (real[c].value_counts(normalize=True)
               .subtract(synth[c].value_counts(normalize=True), fill_value=0).abs().sum())
        for c in C.CAT_COLS
    ])
    corr = np.abs(real[C.NUM_COLS].corr() - synth[C.NUM_COLS].corr()).values
    corr_gap = np.nanmean(corr[np.triu_indices_from(corr, k=1)])

    # Détection : échantillons de même taille
    n = min(len(real), len(synth))
    both = pd.concat([real.sample(n, random_state=seed), synth.sample(n, random_state=seed)])
    lab = np.r_[np.zeros(n), np.ones(n)]
    det = cross_val_score(LGBMClassifier(n_estimators=200, verbose=-1, random_state=seed),
                          both[FEATS].astype(float), lab, cv=5, scoring="roc_auc").mean()

    # DCR dans l'espace prétraité (appris sur les défauts d'entraînement)
    prep = make_preprocessor().fit(train_pos[FEATS])
    nn = NearestNeighbors(n_neighbors=1).fit(prep.transform(train_pos[FEATS]))
    dcr_synth = np.median(nn.kneighbors(prep.transform(synth[FEATS]))[0])
    dcr_real = np.median(nn.kneighbors(prep.transform(real[FEATS]))[0])
    exact_copies = (nn.kneighbors(prep.transform(synth[FEATS]))[0][:, 0] < 1e-9).mean()

    return {"ks_num": ks, "tvd_cat": tvd, "corr_gap": corr_gap, "detection_auc": det,
            "dcr_ratio": dcr_synth / dcr_real, "copies_exactes": exact_copies}


def main(path, seed=C.SEED):
    df = clean(load_raw(path))
    train, val, _ = split(df, seed=seed)
    # "Oracle" : LightGBM entraîné sur tout le train réel. Un bon défaut synthétique
    # doit recevoir un score proche de celui des vrais défauts.
    from sklearn.pipeline import Pipeline
    from src.models import get_models
    oracle = Pipeline([("prep", make_preprocessor()), ("clf", get_models()["lightgbm"])])
    oracle.fit(train[FEATS], train[C.TARGET])
    score = lambda d: oracle.predict_proba(d[FEATS])[:, 1].mean()  # noqa: E731
    print(f"Score oracle moyen : vrais défauts {score(val[val[C.TARGET] == 1]):.3f}, "
          f"vrais non-défauts {score(val[val[C.TARGET] == 0]):.3f}")
    real_ref = val[val[C.TARGET] == 1][FEATS].reset_index(drop=True)
    rows, examples = [], {}
    for level in C.IMBALANCE_LEVELS:
        tr = make_imbalanced(train, level, seed=seed)
        train_pos = tr[tr[C.TARGET] == 1][FEATS]
        tag = f"{tr[C.TARGET].mean():.0%}"
        # SMOTE : on isole les lignes ajoutées (après les lignes d'origine)
        X_s, _, _ = resample(tr[FEATS], tr[C.TARGET], "smote", seed=seed)
        smote_new = X_s.iloc[len(tr):].astype(tr[FEATS].dtypes).reset_index(drop=True)
        gens = {"SMOTE-NC": smote_new}
        for mode, label in [("cond", "TabDDPM cond."), ("minority", "TabDDPM défauts")]:
            if synth_path(seed, level, mode).exists():
                gens[label] = pd.read_csv(synth_path(seed, level, mode))[FEATS]
        for name, synth in gens.items():
            rows.append({"taux_defaut_train": tag, "methode": name,
                         **fidelity(real_ref, synth, train_pos, seed),
                         "score_oracle": score(synth)})
        if level is None:
            examples = {"Réel (validation)": real_ref, **gens}

    res = pd.DataFrame(rows).round(3)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS / "synthetic_quality.csv", index=False)
    print("\n", res.to_string(index=False))
    plots(examples)


def plots(examples):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    colors = {"Réel (validation)": "#333333", "SMOTE-NC": "#DD8452",
              "TabDDPM cond.": "#4C72B0", "TabDDPM défauts": "#55A868"}
    # 1. Distributions marginales
    cols = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1", "EDUCATION"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), cols):
        lo, hi = examples["Réel (validation)"][c].quantile([0.01, 0.99])
        for name, d in examples.items():
            ax.hist(d[c].clip(lo, hi), bins=30, density=True, histtype="step", lw=2,
                    color=colors[name], label=name)
        ax.set_title(c)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Défauts : réels vs synthétiques (taux naturel)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "20_synth_distributions.png", dpi=150); plt.close(fig)

    # 2. Projection ACP
    prep = make_preprocessor().fit(examples["Réel (validation)"][FEATS])
    pca = PCA(2).fit(prep.transform(examples["Réel (validation)"][FEATS]))
    fig, axes = plt.subplots(1, len(examples) - 1, figsize=(6 * (len(examples) - 1), 5),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    real_2d = pca.transform(prep.transform(examples["Réel (validation)"][FEATS]))
    for ax, (name, d) in zip(axes, [(k, v) for k, v in examples.items() if k != "Réel (validation)"]):
        s2d = pca.transform(prep.transform(d[FEATS].sample(min(2000, len(d)), random_state=0)))
        ax.scatter(real_2d[:, 0], real_2d[:, 1], s=4, alpha=0.4, c=colors["Réel (validation)"], label="Réel")
        ax.scatter(s2d[:, 0], s2d[:, 1], s=4, alpha=0.4, c=colors[name], label=name)
        ax.set_title(f"ACP : réel vs {name}"); ax.legend(markerscale=4)
    fig.tight_layout(); fig.savefig(C.FIGURES / "21_synth_pca.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    main(p.parse_args().data)
