# CreditFlow — Remise PFM

## Exécution (Windows / macOS / Linux)
Décompresser le dossier, ouvrir un terminal **dans CreditFlow**. Python 3.11 ou 3.12 recommandé.

```bash
python -m pip install -r requirements.txt
python run_final.py
python -m jupyter notebook CreditFlow_Final.ipynb
```

## Streamlit dashboard

Run from the `CreditFlow` directory. Python 3.11 or 3.12 is recommended. On Windows, create a project-local environment if needed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

If this workspace's existing `.venv-manim` has the requirements installed, use `.\.venv-manim\Scripts\python.exe -m streamlit run streamlit_app.py`. On macOS/Linux, use `python3 -m venv .venv`, activate it, install `requirements.txt`, and run `python -m streamlit run streamlit_app.py`. Open the local URL printed by Streamlit (normally `http://localhost:8501`).

The compact top bar opens **Overview**, **Customer Predictions**, **Model Comparison**, and **Analytics**. A light sidebar also opens a historical **Customers** view. On first launch, all five original notebook models are rebuilt once from the frozen configurations on the shared training split and cached for page and customer changes. M2 and M3 are the validation-selected demo models; optional selectors permit comparison with M1, M4, and M5. The customer form starts with a real held-out row; edited inputs are illustrative scenarios, never reported evaluation data. Plotly charts and comparison tables use the official local UCI dataset and recorded real-data metrics. Shared visual styles live in `dashboard.css`, and reusable interface components live in `dashboard_ui.py`.

No model weights, notebook cells, dataset rows, or Manim source files are changed by the dashboard. The Streamlit cache is in memory; restarting the server rebuilds models. The current Windows `python` on PATH is MSYS Python without the project dependencies, so use a virtual environment's Python executable.

Le script `run_final.py --source chemin` permet d’utiliser un fichier déjà téléchargé. Le notebook peut également être exécuté par **Restart Kernel and Run All**. Le calcul M2 (CV) et KNN peut prendre plusieurs minutes. `prepare_data.py --source chemin` accepte le ZIP officiel, le XLS original ou un CSV conforme. Si le téléchargement échoue, télécharger manuellement l'archive UCI via `data/README.md`. Aucun chiffre bancaire ne doit être annoncé avant exécution réelle.

## Manim
Dans un environnement où Manim, LaTeX et FFmpeg sont installés : `python -m pip install -r requirements-manim.txt`, puis `python render_manim.py`. Les cinq MP4 sont copiés dans `manim/`. Les sources M1 et M2 ont été conservées; M3–M5 ont été ajoutées. Les animations sont pédagogiques, non des résultats bancaires.

## À faire avant remise
1. Ajouter les **cinq noms et filières** dans le commentaire du notebook, le titre de la présentation et le commentaire de soumission.
2. Récupérer le vrai dataset, exécuter le notebook et régénérer la présentation avec `python make_slides.py` (les métriques calculées seront lues dans `results/`). Vérifier les résultats, les expliquer et ne pas modifier les hyperparamètres à partir du test.
3. Rendre les cinq clips Manim. Chaque membre enregistre exactement deux minutes selon `presentation/VIDEO_PLAN.md`; assembler un fichier de 10 min, avec les clips.
4. Vérifier l'ouverture du notebook, les sorties et l'interface, les slides et la vidéo; remettre une seule fois par le responsable.

## Intégration
Les cellules M1–M4 proviennent des notebooks livrés par les membres; les sorties anciennes sont supprimées. Le notebook M2 comprend une synthèse calculée. `common.py`, M5 (KNN), comparaisons, widget, scripts de préparation, Manim M3–M5, deck et plan vidéo sont des ajouts d'intégration. Le dataset UCI officiel est inclus dans `data/credit_card_clients.csv`; les métriques réelles vérifiées sont dans `ml_verification_results.json`. Voir `VERIFICATION.md` pour les contrôles réalisés et les limites.
