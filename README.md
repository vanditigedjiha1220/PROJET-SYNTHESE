# Prédiction et simulation de la consommation électrique des ménages

Application de prédiction et de comparaison de scénarios de consommation électrique mensuelle à partir des données REFIT (`House1` à `House5`, `House11`).

## Contenu

- `streamlit_app.py` : interface web Streamlit.
- `src/prepare_dataset.py` : nettoyage des séries brutes et agrégation journalière/mensuelle.
- `src/features.py` : construction des variables et découpage chronologique `train / val / test`.
- `src/train_models.py` : entraînement de la régression linéaire, du MLP PyTorch et du Random Forest.
- `src/scenario_engine.py` : simulation mensuelle avec gestion des équipements et profils climatiques.
- `src/app.py` : interface web locale sans dépendance externe.
- `notebooks/TPE-Sujet10-Prediction-Consommation.ipynb` : notebook d'analyse et de modélisation.
- `data/` : jeux de données agrégés et métadonnées.
- `artifacts/` : modèles entraînés et métriques.

## Lancement

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
