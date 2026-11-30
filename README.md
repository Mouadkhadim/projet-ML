# Données tabulaires synthétiques par modèles de diffusion pour le déséquilibre des classes — scoring de crédit

**Question étudiée :** quand les défauts de paiement deviennent rares dans les données d'entraînement, est-ce que générer des « faux défauts » réalistes avec un modèle de diffusion (TabDDPM) améliore le modèle de scoring mieux que les méthodes classiques (pondération, sur-échantillonnage, SMOTE) ?

## Données
**Default of Credit Card Clients** (UCI, Yeh & Lien 2009) : 30 000 clients taïwanais, 23 variables, cible = défaut de paiement le mois suivant (~22 % de positifs). C'est aussi l'un des jeux de données de l'article TabDDPM (« default »), ce qui permet de se comparer à leur configuration.
Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (licence CC BY 4.0)

Le fichier `data/raw/default of credit card clients.xls` est inclus dans le dépôt (licence CC BY 4.0, source citée ci-dessus).

Traitements : codes non documentés de `EDUCATION` (0, 5, 6) et `MARRIAGE` (0) regroupés  en « autres », suppression des doublons et de l'identifiant.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Exécution (depuis la racine du dépôt)
```bash
bash run_all.sh            # tout le pipeline (~1 h 30 sur CPU)
streamlit run app/app.py   # démo
```
Ou étape par étape :

| Étape | Commande | Sorties |
|---|---|---|
| 1. EDA | `python -m scripts.eda` | `reports/figures/0*.png` |
| 2. Génération TabDDPM | `python -m scripts.generate_synthetic` | `data/processed/synth/` (cache) |
| 3. Expérience principale | `python -m scripts.run_experiments` | `results/experiments_*.csv`, `10_pr_auc_vs_desequilibre.png` |
| 4. Qualité des données synthétiques | `python -m scripts.evaluate_synthetic` | `results/synthetic_quality.csv`, `2*.png` |
| 5. SHAP, erreurs, modèle final | `python -m scripts.interpret --rate 0.05` | `3*.png`, `results/error_profiles.csv`, `models/` |

Test rapide sans le vrai fichier : `python -m tests.make_mock_data` puis `STEPS=800 SEEDS=1 bash run_all.sh tests/mock_credit.csv` (résultats sans valeur, sert uniquement à vérifier que le code tourne).

## Protocole expérimental
1. **Split** stratifié train / val / test (70 / 15 / 15) sur les données brutes, avant tout prétraitement appris (pas de fuite).
2. **Déséquilibre contrôlé :** la classe « défaut » du train est sous-échantillonnée pour obtenir 22 % (naturel), 10 %, 5 % et 2 % de défauts. Val et test gardent la distribution réelle.
3. **Rééquilibrage** du train uniquement, jusqu'à 50/50 :
   - `none` : rien ;
   - `weights` : pondération des classes ;
   - `ros` : duplication aléatoire des défauts ;
   - `smote` : SMOTE-NC ;
   - `tabddpm` : défauts générés par TabDDPM, entraîné sur le train de chaque configuration et conditionné sur la classe.
4. **Prétraitement** (standardisation, one-hot) appris sur le train rééquilibré.
5. **Modèles :** Dummy et régression logistique (baselines), LightGBM, XGBoost.
6. **Évaluation :**
   - métriques : PR-AUC (principale), ROC-AUC, F1, rappel, précision, Brier ;
   - seuil de décision choisi sur la validation ;
   - moyenne ± écart-type sur 3 seeds.
7. **Qualité des données synthétiques** (SMOTE vs TabDDPM, comparées aux défauts réels de la validation) :
   - test KS (numérique), TVD (catégoriel), écart des corrélations ;
   - AUC d'un classifieur réel/synthétique ;
   - DCR (détection de copie des données d'entraînement).
8. **Interprétabilité :** SHAP (TreeExplainer) avec et sans données synthétiques, et analyse des faux négatifs / faux positifs.

## TabDDPM
Le code du modèle (`third_party/tab_ddpm/`) est celui de l'article (yandex-research/tab-ddpm, licence MIT). Modifications :
- suppression des `print` à chaque pas de génération ;
- dans `src/tabddpm.py`, *clipping* de x₀ prédit pendant la génération. L'argument `clip_denoised` existe dans le code original mais n'est pas appliqué. Sans ce clipping, avec un entraînement court sur CPU, la génération diverge (valeurs aberrantes).

Hyperparamètres :
- débruiteur MLP [256, 1024] (configuration `ddpm_mlp_best` de l'article pour ce jeu de données) ;
- 1000 pas de diffusion, planning cosinus ;
- transformation quantile → loi normale pour les variables numériques ;
- 5000 itérations, au lieu de 30 000 sur GPU dans l'article.

**Écart à l'article :** les statuts de paiement `PAY_x` sont traités par la diffusion **catégorielle** (multinomiale) et non gaussienne. Ces variables ne prennent que 11 valeurs et sont concentrées sur -1, 0 et 2 ; la transformation quantile les déforme. Test sur seed 42, taux naturel, distance KS entre défauts synthétiques et réels pour `PAY_0` (la variable la plus prédictive) : 0,156 en numérique contre 0,060 en catégoriel.

## Contenu déjà calculé
Le dépôt contient les résultats de l'exécution complète : données synthétiques TabDDPM (`data/processed/synth/`), tableaux (`results/`), figures (`reports/figures/`) et modèle final (`models/`). La démo se lance donc directement avec `streamlit run app/app.py`, sans relancer les 2 h 30 de calcul.

## Déploiement (Streamlit Community Cloud)
**Application en ligne : https://projet-ml-rwupk6qkmewjnyomkhabuw.streamlit.app**

Pour la redéployer :
1. Se connecter sur https://share.streamlit.io avec le compte GitHub propriétaire du dépôt.
2. **Create app** → dépôt `projet-ML`, branche `main`, fichier principal `app/app.py`.
3. Dans **Advanced settings**, choisir Python **3.13**.
4. **Deploy**. Les dépendances sont lues dans `app/requirements.txt` (version allégée, sans PyTorch).

## Rapport
Le rapport LaTeX (classe ECC) et son PDF sont dans `rapport/`.

## Structure
```
src/          config, données/split, prétraitement, rééquilibrage, modèles, métriques, wrapper TabDDPM
scripts/      eda, generate_synthetic, run_experiments, evaluate_synthetic, interpret
third_party/  code original TabDDPM (MIT)
app/          application Streamlit
rapport/      rapport LaTeX et PDF
data/         raw (non versionné), processed (cache des données synthétiques)
results/      tableaux        reports/figures/  figures        models/  modèle final
```

## Références
- Kotelnikov et al. (2023), *TabDDPM: Modelling Tabular Data with Diffusion Models*, ICML.
- Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS.
- Hoogeboom et al. (2021), *Argmax Flows and Multinomial Diffusion*, NeurIPS.
- Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling Technique*, JAIR.
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS.
- Yeh & Lien (2009), *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, Expert Systems with Applications.
