# CreditFlow — Guide détaillé M1

## 1. Périmètre et intégration
Copier `notebooks/01_linear.ipynb`, `manim/m1.py` et `presentation/M1_slides.md` dans les dossiers correspondants du dépôt CreditFlow. Ne pas remplacer `common.py`, le CSV, les notebooks M2–M5 ou le notebook final. M5 fournit le CSV canonique et les splits 19200/4800/6000. Le notebook importe `load_task('R')` et `R_FEATURES`, sans nouveau split. Les identifiants ne sont jamais des entrées. Les 15 variables sont PAY_2 à PAY_6, BILL_AMT2 à BILL_AMT6 et PAY_AMT2 à PAY_AMT6. La cible PAY_AMT1 est le paiement de septembre; aucune observation de septembre ni donnée démographique n'entre dans le modèle.

## 2. Mathématiques
Pour m clients et p variables, X est une matrice m × p, w un vecteur p, b un scalaire et y un vecteur m. La prédiction est Xw+b. Le résidu e = Xw+b−y. Le coût J = somme(e²)/(2m). En dérivant chaque carré, le facteur 2 s'annule : gradient w = Xᵀe/m, gradient b = moyenne(e). Les deux mises à jour utilisent le même résidu avant modification : w ← w−α gradient w et b ← b−α gradient b. Batch signifie que chaque mise à jour utilise tout le train. La fonction est convexe; les colonnes corrélées peuvent ralentir la convergence.

## 3. Code et preprocessing
`M1Linear.fit` sélectionne les colonnes, calcule moyenne et écart-type population sur le train, remplace les écarts-types nuls par 1, initialise les coefficients à zéro, puis effectue 500 mises à jour. La cible est toujours standardisée : t=(y−moyenne)/écart-type; ceci est autorisé par le contrat. `predict` réutilise les statistiques apprises, inverse la transformation de la cible et renvoie un tableau 1D en NT$. Le modèle simple accepte lui aussi les 15 colonnes canoniques et sélectionne PAY_AMT2 en interne. Les coûts après chaque mise à jour sont conservés dans `loss_history`. Les coûts non finis ou supérieurs à 10^12 sont signalés comme divergents (seuil de sécurité choisi pour ce notebook).

## 4. Expériences
Pour chaque variante simple/multiple, tester α=0.001, 0.01, 0.1 sur entrées standardisées; tester 0.01 sans scaling pour illustrer la divergence possible, puis un taux brut prudent 0.5/(1+moyenne des normes carrées des lignes). Ce dernier est fondé sur une borne de la courbure du coût avec biais. Le budget de 500 itérations est un choix expérimental, non une garantie de convergence. Le tableau de validation permet de comparer les variantes et les courbes montrent la convergence. Sélectionner uniquement la plus petite RMSE validation, enregistrer les métriques puis évaluer le modèle choisi sur test. Ne pas retoucher les paramètres après consultation du test.

## 5. Métriques
MSE = moyenne des erreurs carrées (NT$²); RMSE = racine de MSE (NT$); MAE = moyenne des erreurs absolues (NT$); R² = 1−SSE/SST (sans unité, peut être négatif). La baseline prédit la moyenne du train. Les métriques sont calculées sur les paiements originaux, pas sur la cible standardisée. Le nuage observé/prédit et le nombre de prédictions négatives illustrent les limites. Ne pas écrêter les sorties.

## 6. Vérification manuelle
X=[0,2], y=[0,2], cible standardisée [-1,1]. Au départ w=b=0, e=[1,-1], gradient w=-1, gradient b=0. Pour α=0.1, w=0.1, b=0, prédictions standardisées [0,0.2], coût (1+0.64)/4=0.41. Prédictions originales [1,1.2]. Le notebook vérifie ces valeurs par assertions. Un test externe synthétique a également vérifié la récupération d'une relation linéaire exacte à 15 variables. Ces tests ne sont pas des résultats UCI.

## 7. Contrat de livraison
`m1_model.fit(X_train,y_train)` renvoie self; `predict(X)` accepte une ou plusieurs lignes brutes. `m1_result` contient model, task='R', params, val_metrics, metrics, test_ids, predictions, scores=None. Les clés de métriques sont mse, rmse, mae, r2. Les noms spécifiques sont préfixés M1/m1_. Aucun import d'un autre notebook, aucun estimateur sklearn. M5 compare M1 à M2 sur les mêmes IDs et sélectionne le modèle de démonstration selon la validation.

## 8. Exécution et animation
Depuis la racine CreditFlow, après réception des fichiers M5 : `jupyter notebook notebooks/01_linear.ipynb`, puis Restart Kernel and Run All. Vérifier les assertions, les courbes, les métriques et le dictionnaire final. Dans un environnement Manim avec LaTeX et FFmpeg : `manim -qm manim/m1.py M1ResidualsGD`. La scène dure environ 19 secondes, illustre les résidus et le test manuel. Copier le MP4 généré dans manim/ selon la convention du groupe. Le support de présentation est un plan Markdown et une narration à compléter avec les résultats réels.

## 9. Questions d'examen
1. Pourquoi le facteur 1/2 dans le coût ? Il simplifie la dérivée.
2. Pourquoi standardiser sur train seulement ? Pour éviter la fuite de données.
3. Que se passe-t-il si α est trop grand ? Oscillation ou divergence.
4. Pourquoi RMSE plutôt que MSE pour interpréter les erreurs ? Même unité que la cible.
5. Pourquoi exclure septembre des entrées ? Les observations ne sont pas disponibles à la date de prévision.

## 10. État de vérification et limites
Le code du modèle et le test manuel ont été exécutés avec succès, ainsi qu'un test de récupération synthétique. Le dataset canonique et common.py ne sont pas fournis : aucune métrique réelle ni exécution intégrale sur UCI n'est revendiquée. Manim n'est pas installé dans l'environnement de préparation : source fournie, MP4 non rendu. Le support n'est pas un PPTX et la narration n'est pas enregistrée. Ces étapes restent à finaliser avec les fichiers et l'environnement du groupe. La compatibilité est vérifiée contre la spécification, pas contre les implémentations encore absentes des autres membres.
