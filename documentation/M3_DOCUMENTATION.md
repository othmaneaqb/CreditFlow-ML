# CreditFlow — Documentation M3 (synthèse)

## Objectif
Classification binaire du défaut de paiement du mois suivant, à partir de 19 variables financières. Modèle logistique linéaire développé en NumPy ; `sklearn` seulement pour les métriques.

## Fonctions et choix

| Fonction | Rôle et choix d’implémentation |
|---|---|
| `m3_sigmoid(z)` | Score dans [0,1] ; NumPy vectorisé et `logaddexp` pour la stabilité. |
| `m3_compute_loss(y_true,y_pred)` | Binary Cross-Entropy ; `clip` contre `log(0)` et vérification des classes. |
| `m3_compute_gradients(X,y,w,b)` | Calcul des gradients `X.T @ (a-y)/m` et `mean(a-y)` ; vectorisation. |
| `m3_gradient_descent(X,y,...)` | Descente de gradient batch, initialisation à zéro, historique du coût à chaque mise à jour ; loss stable sur logits. |
| `M3LogisticRegression.fit(X,y)` | Apprentissage et standardisation sur train uniquement (`ddof=0`, std nulle → 1). |
| `predict_score(X)` | Réutilise les statistiques et paramètres appris ; aucune nouvelle adaptation. |
| `predict(X)` | Classification `score >= 0.5`, sortie entière. |
| `m3_evaluate_model(y_true,y_pred)` | Accuracy, precision, recall, F1, matrice de confusion ordonnée [0,1] ; `zero_division=0`. |

## Tests et visualisations
Tests centralisés sur des **données artificielles** : sigmoid, loss, gradients calculés à la main et par différences finies, convergence, `fit`, scores, classes, métriques, cohérence entrée individuelle/batch et invariance des paramètres. Graphiques : sigmoid, log loss, convergence et confusion.

## Expériences réelles
À lancer après mise à disposition de `common.py` et de `data/credit_card_clients.csv` par M5 : essais des learning rates 0.001, 0.01 et 0.1, validation au seuil 0.5, étude des seuils 0.30/0.50/0.70 sur validation, test final **une seule fois**. La sortie exigée est `m3_model` / `m3_result`, avec métriques, IDs, prédictions et scores alignés.

## Limites
Scores pas forcément calibrés, dataset historique, variables de statut traitées comme numériques, pas de décision bancaire réelle. Livrables supplémentaires à préparer : animation Manim, slides et contribution orale.
