"""Stratégies de rééquilibrage appliquées au TRAIN uniquement.

Chaque fonction prend (X, y) bruts (DataFrame non prétraité) et renvoie
(X, y, sample_weight). Le prétraitement est appris APRÈS, sur le train
rééquilibré.

- none    : aucun rééquilibrage
- weights : pondération des classes (coût d'erreur plus élevé sur les défauts)
- ros     : sur-échantillonnage aléatoire (duplication de défauts réels)
- smote   : SMOTE-NC (interpolation entre voisins, gère les catégorielles)
- tabddpm     : défauts générés par TabDDPM conditionné sur la classe (article)
- tabddpm_min : défauts générés par TabDDPM entraîné sur les seuls défauts
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC

from src import config as C

METHODS = ["none", "weights", "ros", "smote", "tabddpm", "tabddpm_min"]


def resample(X: pd.DataFrame, y: pd.Series, method: str, synth: pd.DataFrame = None,
             ratio: float = 1.0, seed: int = C.SEED):
    if method == "none":
        return X, y, None
    if method == "weights":
        w = np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0)
        return X, y, w
    if method in ("tabddpm", "tabddpm_min"):
        if synth is None:
            raise ValueError("tabddpm : lancer d'abord scripts/generate_synthetic.py")
        X_res, y_res = add_synthetic(X, y, synth, ratio, seed)
        return X_res, y_res, None
    if method == "ros":
        sampler = RandomOverSampler(sampling_strategy=ratio, random_state=seed)
    elif method == "smote":
        cat_idx = [X.columns.get_loc(c) for c in C.CAT_COLS]
        sampler = SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio, random_state=seed)
    else:
        raise ValueError(f"Méthode inconnue : {method}")
    X_res, y_res = sampler.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name), None


def add_synthetic(X, y, synth: pd.DataFrame, ratio: float = 1.0, seed: int = C.SEED):
    """Ajoute des défauts synthétiques jusqu'à atteindre n_pos / n_neg = ratio."""
    n_needed = int(ratio * (y == 0).sum()) - int((y == 1).sum())
    if n_needed <= 0:
        return X, y
    s = synth.sample(n=n_needed, replace=len(synth) < n_needed, random_state=seed)
    X_out = pd.concat([X, s[X.columns].astype(X.dtypes)], ignore_index=True)
    y_out = pd.concat([y, pd.Series(1, index=range(n_needed), name=y.name)], ignore_index=True)
    return X_out, y_out
