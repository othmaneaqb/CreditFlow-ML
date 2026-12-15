# M1 — Régression linéaire
## Slide 1 — Objectif et méthode
- Prévoir PAY_AMT1 (septembre), historique avril–août, NT$.
- Simple : PAY_AMT2 ; multiple : 15 variables.
- Half-MSE et Batch Gradient Descent ; NumPy uniquement pour le modèle.
## Slide 2 — Expériences et limites
- Trois learning rates, avec/sans standardisation.
- Sélection RMSE validation, test final : MSE, RMSE, MAE, R².
- Insérer les résultats réels du notebook après exécution et le clip Manim.
- Limites : valeurs extrêmes, prédictions négatives, relation linéaire.
## Narration (environ 2 minutes)
Notre objectif est de prévoir le paiement de septembre à partir des données disponibles jusqu'en août. La régression simple utilise uniquement le paiement du mois précédent, tandis que la régression multiple exploite quinze variables historiques. Le modèle calcule une combinaison linéaire des entrées et un biais. Pour apprendre les coefficients, nous minimisons la moitié de l'erreur quadratique moyenne. Le gradient indique la direction dans laquelle le coût augmente, donc nous le soustrayons à chaque itération. L'animation montre les résidus et une mise à jour sur deux observations fictives. Nous standardisons les entrées à partir du train uniquement et ramenons les prédictions dans leur unité originale. Nous comparons trois taux d'apprentissage et les modèles avec ou sans standardisation. Un taux inadapté peut provoquer une divergence. Nous choisissons la configuration sur la RMSE de validation, puis évaluons le modèle retenu sur le test commun et le comparons à la moyenne des paiements d'entraînement. [Présenter ici les chiffres réels.] Enfin, la relation linéaire ne capture pas tous les comportements et les valeurs extrêmes peuvent dégrader les résultats. Les prédictions négatives sont conservées pour montrer cette limite. Notre modèle ne prédit ni le défaut ni les actions bancaires.
