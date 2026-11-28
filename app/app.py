"""Simulation de scoring et exploration des résultats du projet de crédit."""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C

st.set_page_config(page_title="Analyse du risque de crédit", page_icon="📊", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width: 1100px; padding-top: 2.6rem;}
h1, h2, h3 {letter-spacing: -0.035em;}
.risk-panel {background:#123c41; color:#f3fbf8; border-radius:16px; padding:1.25rem 1.6rem;
display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:1rem;}
.risk-scale {flex:1 0 100%; position:relative; height:8px; background:#75959a; border-radius:4px;}
.risk-scale i, .risk-scale span {position:absolute; top:50%; transform:translate(-50%,-50%);}
.risk-scale i {height:20px; border-left:3px dashed #ffd997;}
.risk-scale span {width:14px; height:14px; border-radius:50%; background:white; box-shadow:0 0 0 2px #18393a;}
.risk-axis {flex:1 0 100%; display:flex; justify-content:space-between; align-items:center;}
.risk-panel strong {display:block; font-size:2.7rem; line-height:1.2; font-variant-numeric:tabular-nums;}
.risk-panel small {color:#c1ded8; font-size:.9rem;}
.risk-panel b {display:block; font-size:1.2rem;}
</style>
""")

MODELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "logreg": "Régression logistique",
          "dummy": "Référence naïve"}
METHODS = {"none": "Données réelles seules", "weights": "Pondération des classes",
           "ros": "Duplication aléatoire", "smote": "Interpolation (SMOTE-NC)",
           "tabddpm": "Diffusion conditionnelle", "tabddpm_min": "Diffusion sur défauts seuls"}
CATEGORIES = {
    "SEX": {1: "Homme", 2: "Femme"},
    "EDUCATION": {1: "Master ou doctorat", 2: "Université", 3: "Lycée", 4: "Autre"},
    "MARRIAGE": {1: "Marié(e)", 2: "Célibataire", 3: "Autre"},
}
LABELS = {"AGE": "Âge", "SEX": "Sexe", "LIMIT_BAL": "Plafond de crédit",
          "EDUCATION": "Niveau d’études", "MARRIAGE": "Situation familiale"}
STATUS = {-2: "Aucune consommation", -1: "Payé en totalité", 0: "Crédit renouvelable",
          **{n: f"{n} mois de retard" for n in range(1, 9)}}
for i, pay in enumerate(C.PAY_COLS, 1):
    LABELS.update({pay: f"Statut du paiement · M−{i}", f"BILL_AMT{i}": f"Montant facturé · M−{i}",
                   f"PAY_AMT{i}": f"Montant remboursé · M−{i}"})


def decimal(value):
    return f"{value:.3f}".replace(".", ",")


@st.cache_resource
def load():
    pipe = joblib.load(ROOT / "models/final_model.joblib")
    return pipe, json.loads((ROOT / "models/final_model.json").read_text()), shap.TreeExplainer(pipe["clf"])


st.title("Analyse du risque de crédit")
simulation, research = st.tabs(["Simulation client", "Comparaison des modèles"])

with simulation:
    if not (ROOT / "models/final_model.joblib").exists():
        st.error("Modèle absent. Lancez python -m scripts.interpret depuis le dossier du projet.")
        st.stop()
    pipe, meta, explain = load()
    med, bounds = meta["medians"], meta["ranges"]
    panel = st.empty()
    st.caption("Le modèle estime le risque de défaut le mois suivant. Un score plus élevé indique un risque "
               "estimé plus fort. L’échelle de 0 à 1 ne représente pas une probabilité calibrée.")
    st.subheader("Profil du client")
    st.caption("Le profil initial utilise les valeurs médianes d’entraînement. Chaque modification actualise le score.")
    x = {}
    left, right = st.columns(2)
    x["LIMIT_BAL"] = left.number_input("Plafond de crédit (NT$)", 0, int(bounds["LIMIT_BAL"][1]),
                                      int(med["LIMIT_BAL"]), step=10000)
    x["AGE"] = right.number_input("Âge (années)", int(bounds["AGE"][0]), int(bounds["AGE"][1]), int(med["AGE"]))
    for col, (field, options) in zip(st.columns(3), CATEGORIES.items()):
        x[field] = col.selectbox(LABELS[field], list(options), index=list(options).index(int(med[field])),
                                 format_func=options.get)
    with st.expander("Modifier les six mois de paiements"):
        st.caption("M−1 désigne le mois le plus récent. Les montants sont en dollars taïwanais (NT$).")
        for i, pay in enumerate(C.PAY_COLS, 1):
            a, b, c = st.columns(3)
            x[pay] = a.selectbox(LABELS[pay], list(STATUS), index=list(STATUS).index(int(med[pay])),
                                 format_func=STATUS.get)
            for col, field, minimum, step in [(b, f"BILL_AMT{i}", None, 1000), (c, f"PAY_AMT{i}", 0, 500)]:
                x[field] = col.number_input(LABELS[field], min_value=minimum, value=int(med[field]), step=step)

    frame = pd.DataFrame([x])[C.NUM_COLS + C.CAT_COLS]
    score = pipe.predict_proba(frame)[0, 1]
    threshold = meta["threshold"]
    verdict = "Seuil d’alerte atteint" if score >= threshold else "Sous le seuil d’alerte"
    panel.html(f'<div class="risk-panel"><div><small>Score de risque</small><strong>{decimal(score)}</strong></div>'
               f'<div><b>{verdict}</b><small>Seuil du modèle · {decimal(threshold)}</small></div>'
               f'<div class="risk-scale" aria-hidden="true"><i style="left:{100*threshold}%"></i>'
               f'<span style="left:{100*score}%"></span></div>'
               '<small class="risk-axis"><span>0</span><span>● Score　┆ Seuil d’alerte</span><span>1</span></small></div>')
    st.subheader("Qu’est-ce qui influence ce score ?")
    st.caption("À gauche de zéro, le facteur diminue le score. À droite, il l’augmente. La longueur indique la force de sa contribution.")
    prep = pipe["prep"]
    encoded = pd.DataFrame(prep.transform(frame), columns=prep.get_feature_names_out())
    sv = explain(encoded)[0]
    effects = {}
    for name, effect in zip(encoded.columns, sv.values):
        field = name.split("__", 1)[1]
        if name.startswith("cat__"):
            field = field.rsplit("_", 1)[0]
        effects[field] = effects.get(field, 0) + effect
    ordered = sorted(effects, key=lambda field: abs(effects[field]), reverse=True)
    factors = pd.DataFrame({"Facteur": [LABELS[k] for k in ordered[:5]],
                            "Contribution": [effects[k] for k in ordered[:5]]})
    bars = alt.Chart(factors).mark_bar(size=18, cornerRadius=3).encode(
        y=alt.Y("Facteur:N", sort=factors.Facteur.tolist(), title=None, axis=alt.Axis(labelLimit=190)),
        x=alt.X("Contribution:Q", title="Contribution SHAP (log-odds)"),
        color=alt.condition(alt.datum.Contribution > 0, alt.value("#dd8848"), alt.value("#39a8a0")),
        tooltip=["Facteur:N", alt.Tooltip("Contribution:Q", format="+.3f")])
    zero = alt.Chart(pd.DataFrame({"origine": [0]})).mark_rule(color="#829397").encode(x="origine:Q")
    st.altair_chart((bars + zero).properties(height=160), width="stretch")
    with st.expander("Voir les contributions SHAP détaillées"):
        st.caption("Contributions signées en log-odds. Les modalités d’une même variable sont regroupées.")
        st.dataframe(pd.DataFrame({"Variable": [LABELS[k] for k in ordered],
                                   "Contribution": [effects[k] for k in ordered]}), hide_index=True)

with research:
    st.subheader("Quelle méthode classe le mieux les clients à risque ?")
    st.caption("La précision moyenne (PR-AUC) mesure la qualité du classement. Plus elle est élevée, "
               "plus les défauts se concentrent en tête de liste.")
    path = C.RESULTS / "experiments_raw.csv"
    if path.exists():
        data = pd.read_csv(path)
        a, b = st.columns(2)
        model = a.selectbox("Modèle à comparer", [m for m in MODELS if m in data.model.unique()], format_func=MODELS.get)
        rate = b.selectbox("Défauts dans l’entraînement", sorted(data.train_default_rate.unique(), reverse=True),
                           format_func=lambda r: f"{r:.0%}")
        subset = data[(data.model == model) & (data.train_default_rate == rate)]
        ranking = subset.groupby("method").pr_auc.mean().sort_values(ascending=False).rename(index=METHODS)
        st.caption("Moyenne sur les découpages disponibles. Le test conserve environ 22 % de défauts à tous les taux.")
        st.dataframe(ranking.rename("Précision moyenne").rename_axis("Méthode").reset_index(), hide_index=True,
                     column_config={"Précision moyenne": st.column_config.ProgressColumn(
                         "Précision moyenne", min_value=0., max_value=1., format="%.3f")})
        st.subheader("Que se passe-t-il quand les défauts deviennent rares ?")
        st.caption("Lisez chaque ligne de gauche à droite. Une case plus foncée indique une meilleure précision moyenne.")
        averages = (data.loc[data.model == model].groupby(["method", "train_default_rate"], as_index=False)
                    .pr_auc.mean().rename(columns={"method": "Méthode", "pr_auc": "Précision"}))
        averages["Méthode"] = averages["Méthode"].replace(METHODS)
        averages["Taux"] = averages.train_default_rate.map(lambda r: f"{r:.0%}")
        rates = [f"{r:.0%}" for r in sorted(averages.train_default_rate.unique(), reverse=True)]
        base = alt.Chart(averages).encode(
            x=alt.X("Taux:O", sort=rates, title="Défauts dans l’entraînement", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Méthode:N", sort=ranking.index.tolist(), title=None, axis=alt.Axis(labelLimit=195)),
            tooltip=["Méthode:N", "Taux:O", alt.Tooltip("Précision:Q", format=".3f")])
        cells = base.mark_rect(stroke="white", strokeWidth=1).encode(
            color=alt.Color("Précision:Q", scale=alt.Scale(domain=[0, 0.6], scheme="tealblues", clamp=True), legend=None))
        values = base.mark_text(fontWeight="bold").encode(
            text=alt.Text("Précision:Q", format=".3f"),
            color=alt.condition(alt.datum["Précision"] >= 0.4, alt.value("white"), alt.value("#112d35")))
        st.altair_chart((cells + values).properties(height=34 * len(ranking)), width="stretch")
    else:
        st.info("Les résultats de comparaison sont indisponibles.")
    with st.expander("Explorer la qualité des données synthétiques et les figures"):
        quality = C.RESULTS / "synthetic_quality.csv"
        if quality.exists():
            st.caption("KS et TVD mesurent les écarts de distribution (0 = distributions identiques). "
                       "Une AUC de détection proche de 0,5 indique des données difficiles à distinguer.")
            st.dataframe(pd.read_csv(quality), hide_index=True)
        for name in ["10_pr_auc_vs_desequilibre", "20_synth_distributions", "21_synth_pca", "31_shap_importance_comparaison"]:
            if (C.FIGURES / f"{name}.png").exists():
                st.image(str(C.FIGURES / f"{name}.png"))
