# AirWatch — Prévision PM2.5 à 24h (M1 IA DATA · ISM Dakar)

Amy Diop & Penda Dime

Application Flask servant l'interface **AirWatch_Interactive** (sidebar,
onglets, jauges, bulletin horaire), connectée à votre vrai modèle MLP
entraîné (Keras + calibration isotonique). Le frontend appelle une API
`/api/predict` qui exécute le vrai modèle — il n'y a plus de simulation
côté navigateur.

## Structure du projet

```
PM25_App/
├── app.py                             # Backend Flask (API + sert l'interface)
├── static/
│   └── index.html                     # Interface AirWatch (ex-AirWatch_Interactive.html)
├── app_streamlit_legacy.py            # Ancienne version Streamlit (conservée en référence)
├── requirements.txt
├── Projet_Deep_Learning_Complet.ipynb # Notebook d'entraînement complet
├── artifacts/
│   ├── mlp_pm25.keras                 # Modèle entraîné
│   ├── scaler.pkl
│   ├── calibrateur_iso.pkl
│   ├── feature_cols.pkl
│   ├── hourly_climatology.json
│   ├── metrics.json
│   ├── ablation.json
│   ├── loss_curve.png
│   ├── pred_vs_true.png
│   └── timeseries_sample.png
└── data/
    └── PRSA_data.csv
```

## Lancer l'application

Dans VS Code : ouvrez ce dossier (`File > Open Folder…`), ouvrez un terminal
(`Terminal > New Terminal`), puis :

```bash
pip install -r requirements.txt
python app.py
```

Ouvrez ensuite `http://127.0.0.1:5000` dans votre navigateur. Le modèle
pré-entraîné se charge depuis `artifacts/` — aucun ré-entraînement nécessaire.

Pour relancer l'ancienne interface Streamlit à la place :
`pip install streamlit matplotlib` puis `streamlit run app_streamlit_legacy.py`.

## Onglets de l'application

- **Saisie & Prédiction** : renseignez météo + PM2.5 récent → prédiction
  instantanée, jauge, recommandations par profil.
- **Prévision 24h** : bulletin heure par heure (simulation récursive).
- **Groupes à risque** : recommandations détaillées par profil et par niveau.
- **Seuils OMS** : grille des seuils sanitaires et de l'IQA.
- **Modèle** : architecture, métriques, courbes, étude d'ablation.

## Résultats du modèle (jeu de test)

MAE 11,26 µg/m³ · RMSE 17,62 µg/m³ · R² 0,9504 (après calibration isotonique).

⚠️ Le modèle prédit la PM2.5 de l'heure courante (nowcasting) à partir de la
météo et de l'historique très récent (t-1h, t-2h, t-3h) — la prévision 24h est
obtenue par simulation récursive, ce qui accumule l'incertitude à mesure que
l'horizon s'éloigne (voir le mémoire, section Discussion, pour l'analyse
complète). Entraîné sur des données de Beijing (UCI) : à ré-entraîner sur des
données locales (ex. OpenAQ) avant tout usage à Dakar ou ailleurs en Afrique
de l'Ouest.
