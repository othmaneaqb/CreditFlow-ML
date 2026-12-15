# CreditFlow — Remise PFM

## Exécution (Windows / macOS / Linux)
Décompresser le dossier, ouvrir un terminal **dans CreditFlow**. Python 3.11 ou 3.12 recommandé.

```bash
python -m pip install -r requirements.txt
python run_final.py
python -m jupyter notebook CreditFlow_Final.ipynb
```

## Streamlit dashboard

From the repository root, install `requirements.txt` and run:

```powershell
python -m streamlit run streamlit_app.py
```

The dashboard selects a held-out customer ID, shows historical bills and payments, and fits the frozen notebook model configurations on the training split for a September repayment estimate and October default score. M2 and M3 are selected by validation results; M1, M4 and M5 can be selected for comparison. The feature-row form produces illustrative predictions and does not alter reported evaluation metrics. All source data stays local. On this Windows setup, `.venv-manim\Scripts\python.exe -m streamlit run streamlit_app.py` uses the existing local environment.

Le script `run_final.py --source chemin` permet d’utiliser un fichier déjà téléchargé. Le notebook peut également être exécuté par **Restart Kernel and Run All**. Le calcul M2 (CV) et KNN peut prendre plusieurs minutes. `prepare_data.py --source chemin` accepte le ZIP officiel, le XLS original ou un CSV conforme. Si le téléchargement échoue, télécharger manuellement l'archive UCI via `data/README.md`. Aucun chiffre bancaire ne doit être annoncé avant exécution réelle.

## Manim
Dans un environnement où Manim, LaTeX et FFmpeg sont installés : `python -m pip install -r requirements-manim.txt`, puis `python render_manim.py`. Les cinq MP4 sont copiés dans `manim/`. Les sources M1 et M2 ont été conservées; M3–M5 ont été ajoutées. Les animations sont pédagogiques, non des résultats bancaires.

## À faire avant remise
1. Ajouter les **cinq noms et filières** dans le commentaire du notebook, le titre de la présentation et le commentaire de soumission.
2. Récupérer le vrai dataset, exécuter le notebook et régénérer la présentation avec `python make_slides.py` (les métriques calculées seront lues dans `results/`). Vérifier les résultats, les expliquer et ne pas modifier les hyperparamètres à partir du test.
3. Rendre les cinq clips Manim. Chaque membre enregistre exactement deux minutes selon `presentation/VIDEO_PLAN.md`; assembler un fichier de 10 min, avec les clips.
4. Vérifier l'ouverture du notebook, les sorties et l'interface, les slides et la vidéo; remettre une seule fois par le responsable.

## Intégration
Les cellules M1–M4 proviennent des notebooks livrés par les membres; les sorties anciennes sont supprimées. Le notebook M2 comprend une synthèse calculée. `common.py`, M5 (KNN), comparaisons, widget, scripts de préparation, Manim M3–M5, deck et plan vidéo sont des ajouts d'intégration. Le dataset n'est pas inclus et aucune métrique réelle n'a été exécutée dans l'environnement de préparation. Voir `VERIFICATION.md` pour les contrôles réalisés et les limites.
