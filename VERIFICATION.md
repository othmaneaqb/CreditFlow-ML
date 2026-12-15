# Vérification de la livraison

**Intégration exécutée sur le jeu officiel UCI et vérifiée depuis un noyau Jupyter vierge.**

- Les cellules Python du notebook intégré ont toutes été exécutées dans un dossier temporaire sur un jeu artificiel de 30 000 lignes respectant le schéma; aucune donnée, aucun résultat ni graphique de ce test n'est inclus dans la livraison. Les tests manuels fournis par M1–M4 et ajoutés pour M5 sont passés. Les assertions de dimensions, d'alignement des identifiants et de prédiction ont été exécutées. Le démonstrateur par appel de fonction a fonctionné.
- Le notebook final est valide au format nbformat. Les scripts Python ont été compilés. Le deck initial de 10 slides a été exporté en PDF temporaire et contrôlé visuellement.
- Le dataset officiel a été téléchargé le 15 décembre 2026 avec `prepare_data.py` et converti en `data/credit_card_clients.csv`. Les métriques bancaires réelles figurent ci-dessous; les anciens tests artificiels restent uniquement des tests de calcul.
- Le widget interactif n'a pas été revérifié pendant ce rendu; un appel direct à `cf_show_customer` reste disponible. Les cinq animations Manim ont été rendues et vérifiées sur cette machine Windows (voir ci-dessous).
- M1/M2 : sources Manim et plans de slides reçus; M3/M4 : code et documentation reçus. M5, common, comparaison et application ont été ajoutés. Les cinq clips MP4 et le deck éditable sont fournis. Les slides ou voix propres à M3/M4, les noms/filières et l'enregistrement de la vidéo finale restent à compléter par l'équipe.
- Le notebook M2 conserve les algorithmes et expériences soumis; les analyses TODO ont été remplacées par une synthèse calculée. La présentation se régénère à partir des métriques réelles quand elles existent.

## Rendu Manim sur Windows — 15 décembre 2026

- Python 3.12.3 dans `.venv-manim`; Manim Community 0.20.1. Le `python` trouvé en premier sur `PATH` est MSYS et n'a pas `pip`; utiliser `.venv-manim\Scripts\python.exe`.
- Les commandes `ffmpeg`, `ffprobe` et `latex` ne sont pas présentes sur `PATH`. Aucun logiciel système n'a été installé, conformément au choix de garder les changements dans le projet. Manim utilise PyAV et sa bibliothèque libavcodec 63.24.100 pour l'encodage H.264. Les équations fixes sont des SVG générés avec Matplotlib par `prepare_manim_equations.py` et chargés par `manim/equations.py`, sans TeX externe. Si une équation source change, régénérer les SVG avec un Python disposant de Matplotlib.
- M3 a été rendu en premier par `.venv-manim\Scripts\python.exe -m manim -qm --media_dir manim/media manim/m3.py M3SigmoidLoss`, contrôlé visuellement, puis rerendu après agrandissement de la fonction de coût. M1, M2, M4 et M5 ont ensuite été rendus par `.venv-manim\Scripts\python.exe render_manim.py m1 m2 m4 m5`. M5 a été rerendu après déplacement de la ligne des distances qui touchait la flèche de l'axe.
- `verify_manim.py` a décodé **toutes** les images des cinq fichiers finaux avec OpenCV, vérifié leur nombre, leur cadence, leur taille et leur durée, et produit des planches dans `manim/review/`. Des images de chaque scène, dont les états finaux de M3 et M5, ont été inspectées pour la lisibilité et les chevauchements. Les cinq flux sont H.264, `yuv420p`, au format 16:9.

| Fichier | Durée | Images | Cadence | Résolution | Décodage complet | Contrôle visuel |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `manim/m1.mp4` | 19,00 s | 570 | 30 fps | 1280×720 | OK | Équations et résidus lisibles; pas de chevauchement final |
| `manim/m2.mp4` | 18,80 s | 564 | 30 fps | 1280×720 | OK | Ajustements et coût ridge lisibles |
| `manim/m3.mp4` | 20,00 s | 600 | 30 fps | 1280×720 | OK | Sigmoïde et trois équations lisibles, sans chevauchement |
| `manim/m4.mp4` | 20,00 s | 600 | 30 fps | 1280×720 | OK | Frontière, transformation et note lisibles |
| `manim/m5.mp4` | 19,00 s | 570 | 30 fps | 1280×720 | OK | Distances dégagées de l'axe après correction |

Il ne reste aucun problème de rendu observé dans ces cinq clips. LaTeX et l'exécutable FFmpeg externes restent absents; les scènes livrées fonctionnent avec les SVG et PyAV du projet.

## Vérification ML sur données officielles — 15 décembre 2026

- Source : [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), convertie par `prepare_data.py`. Le CSV canonique a 30 000 lignes, 25 colonnes, 0 valeur manquante et 6 636 cibles positives. SHA-256 : `8c05bc24646b74bec483f240be19bd21483170f029c5a7e30c6553a8ab452e91`.
- `common.py` fournit 15 variables de régression (historique jusqu'à août, sans `PAY_AMT1`) et 19 variables de classification (jusqu'à septembre, sans `default`). Le split stratifié commun donne 19 200 lignes train, 4 800 validation, 6 000 test. Les ID R/C sont identiques pour chaque sous-ensemble, sans intersection entre sous-ensembles. Les cinq notebooks membres ont été inspectés; leurs 56 cellules de code sont toutes présentes à l'identique dans `CreditFlow_Final.ipynb`.
- `run_ml_verification.py` a exécuté les 60 cellules de code du notebook final dans un **nouveau noyau Jupyter**, puis une cellule de contrôle. Aucune cellule n'a échoué. Le contrôle a revérifié `m1_result` à `m5_result` : huit champs contractuels exacts, 6 000 prédictions finies par modèle, ID test alignés, métriques validation/test recalculées depuis les vraies étiquettes, prédiction d'une ligne et de plusieurs lignes. M3/M4/M5 exposent `predict_score()`, avec scores finis dans `[0,1]`, et `predict()` applique le seuil 0,5. Les paramètres de mise à l'échelle sont appris dans `fit()` sur train; aucune fuite de cible ou de données test n'a été trouvée dans les chemins inspectés.
- Les résultats mesurés complets, y compris MSE, MAE, R², précision, rappel et matrices de confusion, sont dans `ml_verification_results.json` et dans `results/` (générés par l'exécution réelle). Résumé :

| Modèle | Validation | Test | Choix et constat |
| --- | ---: | ---: | --- |
| M1, régression linéaire multiple | RMSE 13 200,02 NT$ | RMSE 16 304,36 NT$; R² 0,1910 | 15 variables R |
| M2, polynôme degré 3 + Ridge | RMSE 11 964,90 NT$ | RMSE 19 914,81 NT$; R² −0,2069 | 3 variables R; retenu par validation |
| M3, logistique linéaire | F1 0,4981 | F1 0,4842; accuracy 0,8018 | 19 variables C; retenu par validation |
| M4, logistique non linéaire | F1 0,4133 | F1 0,4222; accuracy 0,8130 | 19 variables C, 209 termes étendus |
| M5, KNN k=15 | F1 0,4664 | F1 0,4748; accuracy 0,8138 | 19 variables C |

**Limite à montrer dans le dashboard :** M2 a la meilleure RMSE de validation mais généralise mal sur test : sa RMSE test de 19 914,81 NT$ dépasse celle de M1 (16 304,36 NT$) et de la baseline moyenne train (18 128,63 NT$). Le choix M2/M3 pour la démonstration reste fondé sur la validation, conformément au cahier des charges; aucune correction basée sur le test n'a été faite. Les scores de classification ne sont pas nécessairement calibrés. Les modèles sont actuellement créés en mémoire par le notebook : le dashboard devra charger ou reconstruire ces objets et respecter les deux dates de disponibilité des variables R et C.

**État : prêt pour l'implémentation de l'interface Streamlit**, avec cette limite de généralisation affichée explicitement. Aucun notebook membre, modèle entraîné ou exigence de projet n'a été modifié pendant cette vérification.

# Git backup and Streamlit dashboard — 15 December 2026

- Created private GitHub repository `othmaneaqb/CreditFlow-ML`. Pushed local `main` commit `e5c36356172bdb6ed16f895c35950f80b7be4038`; `git ls-remote origin refs/heads/main` returned the identical SHA. Active development branch: `feature/streamlit-dashboard`. The local `backup/phase1-verified-2026-12-15` branch remains available.
- The dashboard runs with `.venv-manim\Scripts\python.exe -m streamlit run streamlit_app.py`. It reads the official local UCI dataset through `common.py` and the frozen parameters in `results/selection.json`; it loads the existing model definitions from member notebooks without changing those notebooks. Fitting uses only the shared training split. Regression and classification test IDs were checked for alignment.
- Streamlit `AppTest` ran with no exceptions for default M2/M3, alternate M1/M4, and M5 selections; the feature-row prediction form also completed. The initial held-out ID 6908 gave M2 repayment 6,050.5464 NT$ and M3 score 0.4035905. The UI labels historical values, forecasts, and illustrative edited rows separately.
- Recomputed held-out metrics from freshly fitted notebook definitions: M1 RMSE 16,304.3575456; M2 RMSE 19,914.8104614; M3 F1 0.4841648590; M4 F1 0.4222451081. These match `results/*.csv` and `ml_verification_results.json`. All predictions were finite; single-row predictions worked.
- M5 rerun produced validation F1 0.4670231729 and test F1 0.4744011273 (test confusion matrix `[[4376,297],[822,505]]`). Stored final-notebook values are validation F1 0.4663890541 and test F1 0.4748472026 (`[[4378,295],[822,505]]`). This two-row test difference appears tied to floating-point nearest-neighbor distance ordering across runs/environments; the dashboard comparison table retains the verified notebook result and discloses the rerun difference. No metric was replaced or fabricated.
- `python` on PATH is MSYS Python and lacks NumPy; use the project-local `.venv-manim\Scripts\python.exe` in this Windows workspace or install `requirements.txt` into another local virtual environment.

## Four-page Streamlit interface — 15 December 2026

- Work remained on `feature/streamlit-dashboard`; the initial working tree was clean at `c5e6f9e`. The verified notebooks, `common.py`, dataset, and Manim files were not edited.
- Added fixed left navigation, off-white and white card styling, navy text, muted teal accents, and Plotly charts. Overview shows 30,000 customers and the 19,200/4,800/6,000 split. Customer Predictions labels observed Apr–Aug payments, September repayment forecast, October default score, and observed held-out outcomes separately. Model Comparison uses the actual validation/test metrics in `ml_verification_results.json`. Analytics shows fitted-model learning histories, stored confusion matrices, and threshold precision/recall/F1 recalculated from validation scores.
- All five notebook model definitions are rebuilt once on initial app load using the frozen `results/selection.json` parameters and shared training split, then kept in Streamlit's resource cache. A test replaced the fitting function with an error after initial load; all four page changes and a customer change still completed without retraining.
- Streamlit `AppTest` rendered all four pages with zero exceptions. Customer changes, M1/M5 alternate selections, the feature-row form, and M4/M5 Analytics selections also passed. The default first held-out ID showed M2 `6,050.546380460306` NT$ and M3 score `0.403590521722665`. Independently compiling M2/M3 definitions from `CreditFlow_Final.ipynb` and refitting with its frozen parameters produced **identical predictions for 20 held-out rows** (maximum absolute difference 0). The earlier documented small M5 distance-tie discrepancy remains.
- The local server started at `http://localhost:8501`; HTTP returned `200` and `/_stcore/health` returned `ok`. Browser UI automation timed out before a screenshot could be reviewed, so visual styling was checked from the implemented CSS and page structures rather than a browser image. This is the remaining visual verification limitation.
- M2 produced 176 negative values across the 6,000 held-out rows. Selecting ID 29383 showed the raw `−4,921.676055812835` NT$ forecast and the intended limitation warning; the UI did not clip the prediction.

## Premium dashboard redesign — 15 December 2026

- Redesigned only the Streamlit layer on `feature/streamlit-dashboard`: `streamlit_app.py`, centralized `dashboard.css`, and reusable `dashboard_ui.py`. The notebook model definitions, trained-model code, canonical data, split, stored metrics, Manim scenes, and Jupyter UI remain unchanged.
- The new shared shell has a compact top navigation, light narrow sidebar, academic-prototype indicator, white cards, purple/green/lavender chart palette, and Inter with an Arial fallback. Overview now includes real-data KPIs, selected-model validation/test performance, a repayment chart for held-out ID 6908, validation-ranked classifier leaderboard, actual risk summary, Next Best Action, and the two prediction dates. Customers, Customer Predictions, Model Comparison, and Analytics were rebuilt with compact panels and Plotly charts. No values from the illustrative reference mockups were used as metrics or customer predictions.
- Streamlit `AppTest` rendered Overview (1 chart), Customers (1), Customer Predictions (1), Model Comparison (2), and Analytics (5) without exceptions. Both top and sidebar navigation worked. Customer selection, alternate M1/M5 models, M4/M5 analytics selectors, the historical Customers-to-Predictions link, and the feature-row scenario form passed. After initial fit, replacing the fitting function with an exception still allowed navigation among pages, demonstrating that page changes do not retrain.
- The source-model backend is unchanged; the previous exact M2/M3 parity with the final notebook for 20 held-out rows still applies. The small M5 distance-tie rerun difference documented above remains. The M2 baseline displayed in the redesigned comparison page is loaded from `results/regression.csv`.
- The local Streamlit server returned HTTP `200` and a healthy `/_stcore/health` response after the redesign. Screenshot capture could not be completed: Chrome computer-use accessibility calls timed out and the in-app browser host was unavailable. Automated page checks passed, but visual comparison against the reference at 1440 px remains unverified in this session.
