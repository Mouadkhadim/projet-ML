"""Interprétabilité (SHAP) et analyse des erreurs.

1. Entraîne LightGBM (seed de référence, taux de défaut choisi) :
   - sur le train réel seul (méthode "none")
   - sur le train + défauts TabDDPM (méthode "tabddpm")
2. SHAP (TreeExplainer) sur le test : importance globale, beeswarm, et
   comparaison des importances -> les données synthétiques changent-elles
   ce que le modèle apprend ?
3. Analyse d'erreurs du modèle TabDDPM : matrice de confusion et profil
   moyen des faux négatifs / faux positifs vs vrais positifs.
4. Sauvegarde le modèle TabDDPM (+ seuil) pour l'application Streamlit.

Usage : python -m scripts.interpret [--data chemin] [--rate 0.05]
"""
import argparse
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

from scripts.generate_synthetic import synth_path
from src import config as C
from src.data import clean, load_raw, make_imbalanced, split
from src.evaluate import best_threshold, compute_metrics
from src.models import get_models
from src.preprocess import make_preprocessor
from src.resampling import resample

warnings.filterwarnings("ignore")
FEATS = C.NUM_COLS + C.CAT_COLS
MODELS_DIR = C.ROOT / "models"


def fit_model(X, y):
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", get_models()["lightgbm"])])
    return pipe.fit(X, y)


def shap_values(pipe, X):
    prep = pipe.named_steps["prep"]
    Xt = pd.DataFrame(prep.transform(X), columns=[n.split("__")[1] for n in prep.get_feature_names_out()])
    sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    return sv, Xt


def main(path, rate, mode="minority", seed=C.SEED):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    df = clean(load_raw(path))
    train, val, test = split(df, seed=seed)
    level = None if rate is None else rate
    tr = make_imbalanced(train, level, seed=seed)
    sp = synth_path(seed, level, mode)
    if not sp.exists():
        raise SystemExit(f"{sp.name} absent : lancer d'abord scripts.generate_synthetic")

    pipes, rows = {}, []
    for method in ["none", "tabddpm"]:
        X, y, _ = resample(tr[FEATS], tr[C.TARGET], method,
                           synth=pd.read_csv(sp) if method == "tabddpm" else None, seed=seed)
        pipe = fit_model(X, y)
        thr = best_threshold(val[C.TARGET], pipe.predict_proba(val[FEATS])[:, 1])
        pipes[method] = (pipe, thr)
        rows.append({"method": method, **compute_metrics(
            test[C.TARGET], pipe.predict_proba(test[FEATS])[:, 1], thr)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---------- SHAP ----------
    X_test = test[FEATS].sample(min(2000, len(test)), random_state=seed)
    imp = {}
    for method, (pipe, _) in pipes.items():
        sv, Xt = shap_values(pipe, X_test)
        imp[method] = pd.Series(np.abs(sv).mean(0), index=Xt.columns)
        plt.figure()
        shap.summary_plot(sv, Xt, show=False, max_display=15)
        plt.title(f"SHAP — LightGBM ({'train réel' if method == 'none' else 'train + TabDDPM'})")
        plt.tight_layout(); plt.savefig(C.FIGURES / f"30_shap_beeswarm_{method}.png", dpi=150); plt.close()

    imp = pd.DataFrame(imp).sort_values("tabddpm", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(7, 6))
    y_pos = np.arange(len(imp))
    ax.barh(y_pos - 0.2, imp["none"], 0.4, label="Train réel", color="#999999")
    ax.barh(y_pos + 0.2, imp["tabddpm"], 0.4, label="Train + TabDDPM", color="#4C72B0")
    ax.set_yticks(y_pos); ax.set_yticklabels(imp.index)
    ax.set_xlabel("|SHAP| moyen"); ax.legend(); ax.set_title("Importance des variables")
    fig.tight_layout(); fig.savefig(C.FIGURES / "31_shap_importance_comparaison.png", dpi=150); plt.close(fig)
    rank_corr = imp["none"].rank().corr(imp["tabddpm"].rank(), method="spearman")
    print(f"\nCorrélation de Spearman des rangs d'importance (réel vs TabDDPM) : {rank_corr:.2f}")

    # ---------- Analyse d'erreurs (modèle TabDDPM) ----------
    pipe, thr = pipes["tabddpm"]
    p = pipe.predict_proba(test[FEATS])[:, 1]
    pred = (p >= thr).astype(int)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(test[C.TARGET], pred, ax=ax, colorbar=False,
                                            display_labels=["Non-défaut", "Défaut"])
    ax.set_title(f"Matrice de confusion (seuil {thr:.2f})")
    fig.tight_layout(); fig.savefig(C.FIGURES / "32_confusion.png", dpi=150); plt.close(fig)

    t = test.assign(pred=pred, proba=p)
    groups = {
        "Vrais positifs": t[(t[C.TARGET] == 1) & (t.pred == 1)],
        "Faux négatifs (défauts ratés)": t[(t[C.TARGET] == 1) & (t.pred == 0)],
        "Faux positifs (fausses alertes)": t[(t[C.TARGET] == 0) & (t.pred == 1)],
        "Vrais négatifs": t[(t[C.TARGET] == 0) & (t.pred == 0)],
    }
    cols = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1", "proba"]
    profile = pd.DataFrame({k: v[cols].mean() for k, v in groups.items()}).T
    profile.insert(0, "effectif", [len(v) for v in groups.values()])
    profile.round(2).to_csv(C.RESULTS / "error_profiles.csv")
    print("\nProfil moyen par type de prédiction :\n", profile.round(2).to_string())

    # ---------- Sauvegarde pour l'application ----------
    joblib.dump(pipe, MODELS_DIR / "final_model.joblib")
    meta = {"model": "lightgbm", "method": f"tabddpm_{mode}", "train_default_rate": round(tr[C.TARGET].mean(), 3),
            "threshold": thr, "test_metrics": {k: round(v, 4) for k, v in rows[1].items() if k != "method"},
            "medians": train[FEATS].median().to_dict(),
            "ranges": {c: [float(train[c].min()), float(train[c].max())] for c in FEATS}}
    (MODELS_DIR / "final_model.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"\nModèle sauvegardé dans {MODELS_DIR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    p.add_argument("--mode", choices=["cond", "minority"], default="minority")
    p.add_argument("--rate", type=float, default=0.05,
                   help="taux de défaut du train (0.10, 0.05, 0.02) ; -1 = naturel")
    a = p.parse_args()
    main(a.data, None if a.rate < 0 else a.rate, a.mode)
