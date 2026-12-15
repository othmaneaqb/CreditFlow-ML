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
