# CreditFlow — Project Bible

**PFM Machine Learning · ENSET · Pr. Bouchra Bouihi · 5 students (approved) · 7 days**  
**Status:** Frozen scope / v1.0 · Shared specification for all members and their AI coding agents.

## 1. Project objective

**Academic title:** Prédiction du comportement financier et recommandation d'actions bancaires par apprentissage supervisé from scratch.

CreditFlow is a Jupyter-based banking intelligence application that forecasts repayment amounts, predicts next-month credit card default, compares classical ML algorithms and suggests a simple customer-support action (Next Best Action, NBA).

The goal is to practice the professor's mathematical approach and prepare for the exam. Each member implements a model, explains its mathematics, runs experiments, creates a short Manim animation and presents their contribution.

**In scope:** five ML work packages, one dataset, one final interactive notebook, Manim, presentation and 10-minute video. **Out of scope:** web app, APIs, databases, deployment, ETL, deep learning, multiclass models (optional only after everything else works). No additional predictive model for NBA.

## 2. Dataset and setup (shared)

**UCI — Default of Credit Card Clients**: 30,000 clients, 23 original features, Taiwan, April–September 2005; monetary values in New Taiwan dollars (NT$). UCI reports no missing values.

- Official page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Download ZIP: https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip
- Citation: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. License: CC BY 4.0.

Day 1: M5 downloads the official archive, extracts the XLS and generates the **one canonical CSV**. All members use that exact CSV and shared `common.py`; do not independently download or split other versions. The data archive is not bundled with this document.

```python
# Run once from repository root after placing the extracted XLS in data/.
import pandas as pd
from pathlib import Path
p = Path('data')
df = pd.read_excel(p / 'default of credit card clients.xls', header=1)
df = df.rename(columns={'default payment next month': 'default',
                        'default.payment.next.month': 'default'})
assert df.shape == (30000, 25) and df.ID.is_unique
assert set(df.default.unique()) == {0, 1}
assert not df.isna().any().any()
df.sort_values('ID').to_csv(p / 'credit_card_clients.csv', index=False)
```

If a schema assertion fails, M5 checks the original header/source and corrects the shared file before anyone proceeds. No silent imputations, arbitrary row deletion or synthetic labels.

### Data contract — exact ordered columns

| Field(s) | Meaning |
|---|---|
| `ID` | Customer identifier, never an ML feature |
| `LIMIT_BAL` | Credit limit |
| `PAY_0`, `PAY_2`…`PAY_6` | Repayment status, September back to April; there is no `PAY_1` |
| `BILL_AMT1`…`BILL_AMT6` | Monthly bill amounts, September back to April |
| `PAY_AMT1`…`PAY_AMT6` | Monthly payment amounts, September back to April |
| `default` | Next-month default: 1 = yes, 0 = no |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Excluded from all models |

Preserve raw repayment-status codes (including undocumented `-2` and `0`) and negative bill amounts. Treat status as a numeric feature for this classroom study; document this simplification. Do not interpret undocumented codes as confirmed business categories.

**R — Regression (M1/M2):** predict September payment `PAY_AMT1` using April–August history only. Exclude credit limit here because its as-of date is unspecified.

```python
R_FEATURES = [f'PAY_{i}' for i in range(2, 7)] + \
             [f'BILL_AMT{i}' for i in range(2, 7)] + \
             [f'PAY_AMT{i}' for i in range(2, 7)]  # 15 features
R_TARGET = 'PAY_AMT1'
```

**C — Classification (M3/M4/M5):** predict October default using information through September.

```python
C_FEATURES = ['LIMIT_BAL', 'PAY_0'] + \
             [f'PAY_{i}' for i in range(2, 7)] + \
             [f'BILL_AMT{i}' for i in range(1, 7)] + \
             [f'PAY_AMT{i}' for i in range(1, 7)]  # 19 features
C_TARGET = 'default'
```

Neither the regression target nor September observations may enter R features. Never use default as an input. The two predictions have different as-of dates; do not feed the observed September payment into the August forecast or imply that both forecasts are made on the same date.

## 3. Five independent work packages

| Owner / notebook | Required implementation (NumPy only for model mathematics) | Minimum experiments |
|---|---|---|
| M1 — `01_linear.ipynb` | Simple + multiple linear regression, half-MSE cost, gradient and batch GD | 3 learning rates; scaled vs unscaled inputs; simple vs multiple regression |
| M2 — `02_polynomial.ipynb` | Polynomial feature expansion (univariate + multivariate), regression with GD, L2/Ridge | Degrees 1–4 univariate and 1–3 multivariate; validation error vs degree; 3-fold CV on train and BIC for a small candidate set; Ridge λ sweep |
| M3 — `03_logistic.ipynb` | Linear binary logistic regression: sigmoid, log loss, gradients, GD | Learning-rate convergence; validation thresholds; confusion matrix, precision/recall/F1 |
| M4 — `04_nonlinear_logistic.ipynb` | Polynomial feature mapping + own binary logistic implementation (no dependency on M3) | Degree 1 vs 2; train/validation metrics; 2D decision boundaries with other inputs fixed |
| M5 (project lead) — `05_knn.ipynb` | Euclidean KNN, nearest neighbors, uniform voting; common setup, comparison, notebook NBA integration | k = 1, 3, 5, 9, 15, 25; scaled vs unscaled; compare classifiers and regressors by task |

**Course alignment:** S1–S4 (M1); S5–S6 (M2); S7 (M3); S8 (M4); S9 (M5). S9 OvR/OvO is optional revision, not required. All members still revise the full course.

To keep computation manageable: M1 simple and M2 univariate use `PAY_AMT2`. M1 multiple uses all 15 R features. M2 multivariate uses `PAY_AMT2`, `BILL_AMT2`, `PAY_2` (in that order); compare against degree 1 on those same three inputs to isolate polynomial effects. M4 uses all 19 C features at degree 1/2 (no degree 3+). M5 computes neighbor distances in small query batches (e.g. 128), reusing the top 25 neighbors for the k sweep. Do not allocate the entire test × train × features array.

**Mathematical notation:** use the course's cost/gradient conventions and derive them in Markdown cells. Regression: `J = ||Xθ − y||²/(2m)`, `∇J = Xᵀ(Xθ − y)/m`. Ridge adds `λ||θ_nonbias||²/(2m)` (explicit convention; do not penalize bias). Logistic: `z = Xw+b`, `a = sigmoid(z)`, binary cross-entropy, `∇w = Xᵀ(a−y)/m`, `∇b = mean(a−y)`. KNN: Euclidean distance and majority vote. Explain Bernoulli likelihood in M3, and over/underfitting in M2/M4. BIC for Gaussian-error regression: `m log(MSE_train) + q log(m)`, q includes fitted intercept; compute on same rows/target units and unregularized candidates. BIC is supplementary; use validation/CV for model selection.

## 4. Integration contracts — mandatory

### A. Shared data interface (M5 owns `common.py`)

```python
from common import load_task, R_FEATURES, C_FEATURES
D = load_task('R')  # or 'C'
# D is a dict: X_train, y_train, ids_train,
#              X_val,   y_val,   ids_val,
#              X_test,  y_test,  ids_test, feature_names
```

- X arrays: raw unscaled `np.float64`, shape `(n, 15)` for R or `(n, 19)` for C. y arrays: `(n,)`, float64 NT$ for R, int64 0/1 for C. IDs: `(n,)` integer. `feature_names` is the exact ordered list above.
- One split shared across tasks: sort by ID; use `train_test_split` with `test_size=.20`, `random_state=42`, `stratify=default`; split the remaining 80% again with `test_size=.20`, same seed, stratified on remaining default labels. This gives 19,200 train / 4,800 validation / 6,000 test IDs, aligned across R and C. No overlap. No reshuffling by members.
- All models fit transformations on training data only. Inside CV, refit transformations on each fold's training data. Use validation/CV to tune, freeze settings, then evaluate on test once; no tuning on test. Keep training split fitted models for the demo (no refit required).
- Standardization: `(x−μ)/σ`, population std (`ddof=0`), replace zero std with 1. M1 also demonstrates Min-Max or no scaling. For GD polynomial models: scale raw selected features, expand monomials without duplicate bias, scale expanded features. Keep intercept separate or add one bias column. R models may standardize y for convergence, but MUST inverse-transform outputs and compute metrics in original NT$.

### B. Model interface (each member owns their notebook)

```python
model.fit(X_train, y_train)    # returns self; X always raw canonical columns
model.predict(X)              # (n,), raw NT$ for R; 0/1 integers for C
model.predict_score(X)        # C only: (n,), score of class 1 in [0,1]
```

Each fitted model stores its own scaling, feature subset, learned parameters and hyperparameters. `predict` and `predict_score` must apply exactly the fitted preprocessing; never fit on incoming samples. C prediction at threshold 0.5 uses `score >= 0.5` (KNN even-vote ties are irrelevant for the specified odd k; use stable training order for equal distances). Any validation-tuned threshold is reported separately from the default comparison.

Use stable sigmoid/log loss (e.g. `np.logaddexp`) and detect non-finite/divergent training runs. GD models retain a `loss_history` list (cost after each update) for plots. A model must handle one raw row shaped `(1, p)` and batch inputs. No scikit-learn estimator, optimizer or preprocessing pipeline in the core implementation. sklearn is allowed for split/CV/metrics and optional labeled reference checks only.

### C. Handoff/output contract

At the end of each notebook, expose uniquely named variables (replace X in `mX_` with member number):

```python
mX_model = ...  # best validated, fitted model implementing the interface
mX_result = {
    'model': 'descriptive model name', 'task': 'R',  # or 'C'
    'params': {},         # selected hyperparameters, feature subset, etc.
    'val_metrics': {},    # validation metrics (same keys as test)
    'metrics': {},        # test metrics as specified below
    'test_ids': D['ids_test'].copy(),
    'predictions': mX_model.predict(D['X_test']),
    'scores': None,      # for C, use mX_model.predict_score(D['X_test'])
}
```

**Metric keys:** R: `mse`, `rmse`, `mae`, `r2`; C: `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix` (rows true, columns predicted, order `[0,1]`), positive class = 1, zero division = 0. KNN score = proportion of neighbors with class 1, not a calibrated probability. Show a mean-payment baseline for R and majority-class baseline for C. Compare R only with R, C only with C; report feature-set differences. Save validation metrics from the chosen configuration before opening test results. Select the demo model per task using validation RMSE (R) or validation F1 (C), not test results; preserve nonlinear logistic as a showcased core course model even if it does not win.

**Independence:** every notebook imports only `common.py` and allowed libraries, never another member's notebook or code. M2/M4 can implement their own GD; duplication is intentional for learning and parallel work. Prefix all module-specific class/function/global names `M1`/`m1_`, etc.; use `D` only locally or `mX_D` in notebook cells. Each notebook runs alone from a fresh kernel. M5 merges the actual cells (not screenshots) into the final notebook in member order; shared imports/setup at the top, then a comparison and application section. Use a repo-root working directory or explicitly resolve it from `notebooks/` so paths work in either location. No hidden notebook state or shell dependencies on other members.

## 5. Final notebook application and Manim

`CreditFlow_Final.ipynb` contains: title + all names/filières in a comment; problem and data; five model sections (formula → code → experiments → results); comparison tables/plots; working prediction UI; conclusions and limitations.

**UI (M5, ipywidgets):** select a held-out customer ID, show their historical bills/payments, predicted September repayment (August snapshot), October default score (September snapshot), and the NBA suggestion. Optional model selectors if time permits. Use the actual fitted models, not hardcoded values. Label historical observations and forecasts distinctly. Support a prediction from a new feature row in code. Display negative raw regression predictions honestly as a model limitation; do not silently clip results or metrics.

**NBA rule (October score only):** `<0.30` routine follow-up; `0.30–<0.70` reminder; `≥0.70` offer repayment-support contact. These are arbitrary demonstration thresholds, not validated policy, causal recommendations or automated credit decisions. Scores may be uncalibrated. No sensitive demographics, approval/denial decisions or real customer contact. This is a historical academic prototype, not a deployable banking system.

**Manim:** one short scene per member (15–25 seconds, 16:9, consistent colors/notation, `.py` + `.mp4`). M1 residuals and GD; M2 polynomial terms/degree and Ridge; M3 sigmoid/log loss; M4 nonlinear boundary; M5 distances/voting. Render actual mathematical formulas with `MathTex` and computed or explicitly labeled toy examples. Include clips in the final video; do not substitute static slides for Manim. Each member prepares their own slide(s) and 2-minute narrated contribution. M5 assembles the final 10-minute video.

## 6. Repository and schedule

```text
CreditFlow/
├── PROJECT_BIBLE.md
├── common.py                     # M5: only dataset/splits/shared constants
├── data/credit_card_clients.csv  # M5: canonical dataset
├── notebooks/                    # 01_linear … 05_knn.ipynb
├── manim/                        # m1.py … m5.py + clips
├── presentation/                 # each member's slides + merged deck
├── CreditFlow_Final.ipynb        # M5: final merge and UI
├── requirements.txt
└── README.md                     # run commands and dataset attribution
```

Dependencies: Python 3.11, numpy, pandas, matplotlib, seaborn, scikit-learn, jupyter, ipywidgets, xlrd (XLS import), manim (separate animation environment if needed, with LaTeX/FFmpeg configured). M5 freezes compatible versions on Day 1. Use Git branches per member; do not edit someone else's files or change shared contracts unilaterally.

| Day | Deliverable |
|---|---|
| 1 | M5 publishes dataset, `common.py`, requirements and split checks; everyone tests access and Manim setup |
| 2–3 | Independent core implementations + hand-calculated toy test + formulas |
| 4 | Validation experiments, frozen hyperparameters, test metrics, scene scripts |
| 5 | All five runnable notebooks and rendered Manim clips delivered to M5 |
| 6 | Merge, restart/run all, real prediction UI, combine slides, peer revision |
| 7 | Record/assemble 10-minute video, verify deliverables, one representative submits |

## 7. Definition of done / instructions for every AI agent

- Follow this frozen contract and the assigned notebook only. Write readable, explainable NumPy code, not an overengineered framework. Explain the formulas, shapes, gradients, choices and limitations in the notebook. Do not fabricate outputs or metrics.
- Work on a toy dataset while waiting for shared setup if necessary. Every member verifies a small hand-computed prediction and gradient step (or KNN vote), then runs the real data. Demonstrate reproducible experiments and at least one failure/limitation; high accuracy is not the acceptance criterion.
- Deliver a notebook that runs top-to-bottom after kernel restart, a tested fitted model and result dictionary, plots with labels/units, Manim source/video, and slides. Confirm prediction shapes, finite outputs, shared test IDs, and single-row vs batch consistency. Do not change interfaces without agreement from M5.
- Each member can explain their code without AI, and prepares 3–5 exam-style questions for the group. During peer revision, everyone answers at least one question from each other module.
- Submission checklist: one final `.ipynb` + dataset (and `common.py`/requirements needed to reproduce); presentation supports; 10-minute video with **2 minutes per member**; all 5 names and filières in the notebook comment and submission comment. Include Manim sources/clips and dataset citation. One representative submits.

**Priority if time gets tight:** working from-scratch models, reproducible notebook, interactive prediction, Manim and video first. Extra CV/BIC plots, threshold experiments and UI polish may be reduced by group agreement. No new features this week.
