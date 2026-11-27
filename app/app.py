"""Démo Streamlit : scoring d'un client + explication SHAP + résultats du projet.

Lancer depuis la racine du dépôt :  streamlit run app/app.py
Prérequis : python -m scripts.interpret (crée models/final_model.joblib)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402

st.set_page_config(page_title="Scoring crédit — TabDDPM", layout="wide")

MODEL_PATH = ROOT / "models" / "final_model.joblib"
META_PATH = ROOT / "models" / "final_model.json"

LABELS = {
    "LIMIT_BAL": "Plafond de crédit (NT$)", "AGE": "Âge",
    "SEX": "Sexe", "EDUCATION": "Niveau d'études", "MARRIAGE": "Situation familiale",
    **{f"PAY_{i}": f"Retard de paiement — mois -{j}" for j, i in enumerate([0, 2, 3, 4, 5, 6], 1)},
    **{f"BILL_AMT{i}": f"Montant facturé — mois -{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Montant remboursé — mois -{i}" for i in range(1, 7)},
}
CAT_OPTIONS = {
    "SEX": {1: "Homme", 2: "Femme"},
    "EDUCATION": {1: "Master/doctorat", 2: "Université", 3: "Lycée", 4: "Autre"},
    "MARRIAGE": {1: "Marié(e)", 2: "Célibataire", 3: "Autre"},
}
PAY_HELP = "-2 : pas de consommation, -1 : payé en totalité, 0 : crédit renouvelable, k>0 : k mois de retard"


@st.cache_resource
def load():
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


if not MODEL_PATH.exists():
    st.error("Modèle introuvable. Lancer d'abord : `python -m scripts.interpret`")
    st.stop()

pipe, meta = load()
tab_score, tab_results = st.tabs(["🔎 Scorer un client", "📊 Résultats du projet"])

# ------------------------------------------------------------------ scoring
with tab_score:
    st.title("Probabilité de défaut de paiement")
    st.caption(f"Modèle : LightGBM entraîné avec des défauts synthétiques ({meta['method']}) "
               f"(taux de défaut réel dans le train : {meta['train_default_rate']:.0%}). "
               f"Seuil de décision : {meta['threshold']:.3f}.")

    med, rng = meta["medians"], meta["ranges"]
    x = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Profil")
        x["LIMIT_BAL"] = st.number_input(LABELS["LIMIT_BAL"], 0, int(rng["LIMIT_BAL"][1]),
                                         int(med["LIMIT_BAL"]), step=10000)
        x["AGE"] = st.slider(LABELS["AGE"], int(rng["AGE"][0]), int(rng["AGE"][1]), int(med["AGE"]))
        for c, opts in CAT_OPTIONS.items():
            x[c] = st.selectbox(LABELS[c], list(opts), format_func=opts.get,
                                index=list(opts).index(int(med[c])) if int(med[c]) in opts else 0)
    with c2:
        st.subheader("Historique de paiement")
        for c in C.PAY_COLS:
            x[c] = st.slider(LABELS[c], -2, 8, int(med[c]), help=PAY_HELP)
    with c3:
        st.subheader("Montants")
        for i in range(1, 7):
            x[f"BILL_AMT{i}"] = st.number_input(LABELS[f"BILL_AMT{i}"], value=int(med[f"BILL_AMT{i}"]), step=1000)
            x[f"PAY_AMT{i}"] = st.number_input(LABELS[f"PAY_AMT{i}"], min_value=0,
                                               value=int(med[f"PAY_AMT{i}"]), step=500)

    X = pd.DataFrame([x])[C.NUM_COLS + C.CAT_COLS]
    p = float(pipe.predict_proba(X)[0, 1])
    risky = p >= meta["threshold"]
    st.divider()
    m1, m2 = st.columns([1, 2])
    with m1:
        st.metric("Score de risque", f"{p:.3f}")
        (st.error if risky else st.success)(
            "⚠️ Risque de défaut élevé" if risky else "✅ Risque de défaut faible")
        st.caption("Le score n'est pas une probabilité calibrée : le modèle a été entraîné "
                   "sur des classes rééquilibrées. Seule la comparaison au seuil a un sens.")
    with m2:
        prep = pipe.named_steps["prep"]
        names = [n.split("__")[1] for n in prep.get_feature_names_out()]
        Xt = pd.DataFrame(prep.transform(X), columns=names)
        explainer = shap.TreeExplainer(pipe.named_steps["clf"])
        sv = explainer(Xt)
        fig = plt.figure()
        shap.plots.waterfall(sv[0], max_display=10, show=False)
        plt.title("Contribution de chaque variable au score (SHAP, log-odds)")
        st.pyplot(fig, clear_figure=True)

# ------------------------------------------------------------------ résultats
with tab_results:
    st.title("Résultats")
    summary = C.RESULTS / "experiments_raw.csv"
    if summary.exists():
        res = pd.read_csv(summary)
        model = st.selectbox("Modèle", sorted(res["model"].unique()), index=1)
        pivot = res[res["model"] == model].pivot_table(
            index="method", columns="train_default_rate", values="pr_auc", aggfunc="mean")
        st.subheader(f"PR-AUC moyenne sur le test — {model}")
        st.dataframe(pivot.style.format("{:.3f}").highlight_max(axis=0), width="stretch")
    quality = C.RESULTS / "synthetic_quality.csv"
    if quality.exists():
        st.subheader("Qualité des données synthétiques")
        st.dataframe(pd.read_csv(quality), width="stretch")
    for f in ["10_pr_auc_vs_desequilibre.png", "20_synth_distributions.png",
              "21_synth_pca.png", "31_shap_importance_comparaison.png"]:
        if (C.FIGURES / f).exists():
            st.image(str(C.FIGURES / f))
