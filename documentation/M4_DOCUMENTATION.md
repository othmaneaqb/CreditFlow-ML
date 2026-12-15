# CreditFlow — M4 : Régression logistique non linéaire

## Objectif

Prédire le défaut de paiement binaire (`default` = 0/1) à l'aide d'une régression logistique **implémentée from scratch avec NumPy**, enrichie par un *polynomial feature mapping*. Comparer les degrés **1 et 2** sur les **19 caractéristiques bancaires communes**, sans dépendance au modèle M3.

## 1. Fonction `m4_sigmoid(z)`

**Objectif :** transformer les logits réels en scores dans `[0, 1]`.

**Formule :** $\sigma(z)=1/(1+e^{-z})$.

**Entrée / sortie :** scalaire ou tableau numérique → scores NumPy de même forme.

**Choix :** `np.asarray` et `np.logaddexp` assurent la vectorisation et la stabilité numérique, même pour des valeurs extrêmes.

**Tests :** $\sigma(0)=0,5$ et finitude des résultats pour $z=\pm1000$.

## 2. Fonction `m4_polynomial_features(X, degree)`

**Objectif :** enrichir les variables avec des carrés et interactions pour obtenir des frontières non linéaires.

**Formule (degré 2, deux variables) :** $\phi(x_1,x_2)=[x_1,x_2,x_1^2,x_1x_2,x_2^2]$.

**Entrées / sortie :** `X (m,p)`, `degree` = 1 ou 2 → matrice `(m,q)` ; pour 19 variables, $q=19$ au degré 1 et $q=209$ au degré 2.

**Choix :** `combinations_with_replacement` évite les interactions dupliquées ; aucune colonne constante n'est ajoutée car le biais est séparé.

**Tests :** valeur exacte de la matrice pour deux variables et dimensions pour 19 variables.

## 3. Fonction `m4_log_loss_from_logits(z, y)`

**Objectif :** calculer la Binary Cross-Entropy moyenne pendant l'entraînement.

**Formule :** $J=\frac1m\sum_i[\log(1+e^{z_i})-y_iz_i]$.

**Entrées / sortie :** logits et classes binaires → `float`.

**Choix :** formulation stable avec `np.logaddexp`, sans `log(0)` ni écrêtage artificiel des scores.

**Test :** pour des logits nuls, la perte attendue est $\log(2)$.

## 4. Fonction `m4_compute_gradients(Phi, y, w, b)`

**Objectif :** calculer les dérivées nécessaires à la descente de gradient.

**Formules :** $dw=\Phi^T(a-y)/m$ et $db=\mathrm{mean}(a-y)$.

**Entrées / sortie :** matrice transformée, classes, poids, biais → vecteur `dw` et scalaire `db`.

**Choix :** calcul vectorisé avec NumPy et réutilisation de la sigmoid stable.

**Tests :** comparaison à des gradients calculés manuellement sur deux observations.

## 5. Fonction `m4_evaluate_model(y_true, y_pred)`

**Objectif :** évaluer les classes prédites.

**Métriques :** `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`.

**Choix :** scikit-learn est autorisé pour les **métriques**, avec classe positive 1, `zero_division=0` et matrice ordonnée `[0,1]`.

**Tests :** formats, clés et dimensions de la matrice de confusion.

## 6. Classe `M4NonlinearLogisticRegression`

**Objectif :** encapsuler les paramètres, l'apprentissage et la prédiction à partir des **19 variables brutes**, au degré 1 ou 2.

- **`__init__` :** valide les hyperparamètres et initialise les attributs du modèle.
- **`fit(X_train, y_train)` :** standardise les entrées sur le train, effectue l'expansion polynomiale, standardise les termes étendus, puis apprend poids et biais par batch gradient descent. La perte après chaque mise à jour est stockée dans `loss_history`.
- **`_transform(X)` :** rejoue le prétraitement appris, sans recalculer les statistiques.
- **`predict_score(X)` :** retourne un score de classe 1 par client.
- **`predict(X)` :** retourne des classes entières 0/1 avec le seuil fixé à 0,5.

**Choix :** `ddof=0`, écart-type nul remplacé par 1, biais indépendant, contrôles des dimensions et valeurs finies. La normalisation n'utilise **jamais** validation et test pendant l'ajustement, ce qui évite la fuite de données.

**Tests :** convergence sur jeu fictif, prédiction en lot et ligne unique, conformité des dimensions et absence de modification des paramètres pendant la prédiction.

## 7. Expériences et visualisations

- **Données fictives :** courbe Sigmoid, courbes de log loss, convergence et comparaison de frontières 2D aux degrés 1/2. Ces graphiques illustrent le fonctionnement, sans prétendre mesurer une performance bancaire réelle.
- **Dataset UCI officiel :** charger uniquement `load_task('C')` fourni par M5, conserver les 19 features et les splits communs (19 200 train / 4 800 validation / 6 000 test).
- **Comparaison :** entraînement de degré 1 puis degré 2, calcul des métriques train/validation et observation du risque d'underfitting/overfitting.
- **Frontières 2D réelles :** varier deux caractéristiques (`LIMIT_BAL`, `PAY_0`) en fixant les 17 autres à des médianes de référence ; l'entraînement reste effectué sur toutes les variables.
- **Sélection :** choisir le degré selon le F1 de validation ; réaliser ensuite **une seule** évaluation sur test.

## 8. Contrat d'intégration et limites

Le notebook expose `m4_model` et `m4_result` avec : `model`, `task='C'`, `params`, `val_metrics`, `metrics`, `test_ids`, `predictions`, `scores`. Les prédictions et scores correspondent dans l'ordre aux identifiants du test commun.

**Limites :** une plus forte complexité peut augmenter le surapprentissage ; les scores sigmoid ne sont pas nécessairement calibrés. Les résultats sur données fictives ne valent pas comme résultats UCI. CreditFlow est un prototype pédagogique et ne sert pas aux décisions bancaires réelles.

**À livrer également :** animation Manim (15–25 secondes) sur la frontière non linéaire, fichier source `.py` + clip `.mp4`, slides, contribution orale de 2 minutes et questions de révision.
