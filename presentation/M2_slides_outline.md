# Member 2 — Polynomial Regression and Ridge

## Slide 1 — Model

**Target:** September payment `PAY_AMT1` (NT$), predicted using April–August history.

- Univariate input: `PAY_AMT2`.
- Multivariate inputs, in order: `PAY_AMT2`, `BILL_AMT2`, `PAY_2`.
- Standardize selected raw features, expand polynomial terms, then standardize expanded terms.
- Fit from-scratch NumPy batch gradient descent:
  \[
  \hat y=Zw+b
  \]
- Ridge objective, with unpenalized bias:
  \[
  J(w,b)=\frac{\|Zw+b-y\|^2}{2m}+\frac{\lambda\|w\|^2}{2m}
  \]

## Slide 2 — Experiments

- E1: univariate degrees 1–4; E2: multivariate degrees 1–3.
- Figures: `presentation/figures/m2_e1_curves.png`,
  `presentation/figures/m2_e1_fitted_curves.png`, and
  `presentation/figures/m2_e2_curves.png`.
- Compare 3-fold training-only CV and supplementary BIC:
  **[TODO: state whether BIC agrees with CV and give the observed reason].**
- Ridge lambda sweep and coefficient shrinkage:
  `presentation/figures/m2_e5_ridge.png` and
  `presentation/figures/m2_e5_weight_norm.png`.
- **[TODO: report best validation lambda, validation RMSE, and observed weight-norm change].**

## Slide 3 — Result and limitation

- Selected configuration: **[TODO: features, degree, lambda, and validation RMSE].**
- Validation, test, and train-mean baseline metrics:
  **[TODO: report MSE, RMSE, MAE, and R² from the completed real-data run].**
- Figures: `presentation/figures/m2_final_predicted_actual.png` and
  `presentation/figures/m2_final_residuals.png`.
- Limitation: **[TODO: report the negative prediction count and percentage; do not clip predictions].**

## ~2-minute narration (250–300 words; complete TODOs after the real-data run)

Good morning. I am Member 2, and my task is to predict the September payment amount, `PAY_AMT1`, in New Taiwan dollars from information available through August. The univariate experiment uses `PAY_AMT2`. The multivariate experiment uses `PAY_AMT2`, `BILL_AMT2`, and `PAY_2`, in that order. I kept the group’s canonical split and selected settings using validation data.

My model standardizes selected raw columns using training statistics, expands them into polynomial monomials, and standardizes those expanded columns as well. The prediction is \(\hat y=Zw+b\). I implemented the expansion, scaling, cost, gradient, and batch gradient descent with NumPy. Ridge adds \(\lambda\|w\|^2/(2m)\) to the half-MSE cost. The bias \(b\) is not penalized. I optionally standardize the target for optimization, then inverse-transform predictions so reported metrics stay in NT$.

For E1, I compared univariate degrees 1 through 4. For E2, I compared degrees 1 through 3 on the same three inputs, making degree 1 the multivariate reference. I used three-fold cross-validation on training data and calculated BIC only as a supplementary complexity comparison. The Ridge sweep tests lambda values from zero through \(10^5\), and tracks both validation error and the weight norm.

The selected configuration was **[TODO: selected features, degree, and lambda]**. Its validation RMSE was **[TODO: NT$]**, compared with **[TODO: baseline validation RMSE]** for the train-mean baseline. On the untouched test split, its RMSE was **[TODO: NT$]**, compared with **[TODO: baseline test RMSE]**. The test R² was **[TODO]**. I observed **[TODO: negative prediction count and percentage]** negative predictions; I reported them without clipping. Payment amounts are heavy-tailed, repayment-status codes are treated as numeric, and these uncalibrated, non-causal predictions are not a credit decision tool.
