# Credit Card Fraud Detection

Supervised fraud detection on 284,807 card transactions, of which only 0.17% are fraud. The focus is honest evaluation: every modelling decision is made with cross-validation on the training set, the decision threshold is chosen by business cost, and the test set is scored exactly once.

## Results at a glance

Final model: XGBoost, with a decision threshold of 0.07 chosen by minimising cost on out-of-fold predictions. Evaluated once on a held-out test set of 56,746 transactions containing 95 frauds.

| Metric | Test set | 5-fold CV (training set) |
|---|---|---|
| PR-AUC | **0.821** | 0.845 |
| ROC-AUC | 0.973 | 0.979 |
| Frauds caught (recall) | **73 of 95 (76.8%)** | 314 of 378 (83.1%) |
| Precision | **86.9%** (11 false alarms) | 88.7% (40 false alarms) |
| F1 (fraud class) | 0.816 | 0.858 |
| Estimated fraud losses | **cut by 74%** (14,766 → 3,863) | cut by 75% (43,825 → 10,927) |

Accuracy is 99.9%, but it means nothing here: a model that never predicts fraud scores 99.8%.

## Dataset

- **Source:** [Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Transactions made by European cardholders over two days in September 2013.
- **Rows:** 284,807 transactions, 492 of them fraud (0.173%).
- **Features:** `V1`–`V28` (principal components supplied by the bank; the original features are confidential), `Time` (seconds since the first transaction) and `Amount`. The currency of `Amount` is not stated.
- **Label:** `Class` (0 = normal, 1 = fraud).
- **Cleaning:** 1,081 duplicate rows removed, leaving 283,726 rows and 473 frauds. No missing values.

The CSV is not included in this repository. Download `creditcard.csv` from Kaggle and place it next to the notebook.

## Method

```mermaid
flowchart TD
    A[Load and remove duplicates] --> B[Stratified 80/20 split<br/>test set locked away]
    B --> C[EDA on training rows only]
    C --> D[Features: log Amount,<br/>hour of day as sin/cos]
    D --> E[5-fold stratified CV<br/>compare models by PR-AUC]
    E --> F[Pick threshold on<br/>out-of-fold predictions by cost]
    F --> G[Fit on all training rows<br/>score test set once]
```

### 1. Split first

A stratified 80/20 split (`random_state=42`) gives 226,980 training rows with 378 frauds, and 56,746 test rows with 95 frauds. All exploration and every decision below uses the training rows only.

### 2. Exploratory analysis (training set only)

- **Amount:** frauds cluster near 0, near 1.00 and near 100, while normal transactions spread across roughly 6–90. Even in the most fraud-heavy amount band the fraud rate stays under about 1%, so `Amount` is a weak signal on its own.
- **No extra PCA needed:** `V1`–`V28` are already principal components (largest pairwise |r| = 0.042).
- **Amount and the V features:** `Amount` correlates moderately with `V2`, `V20`, `V7` and `V5` (|r| 0.36–0.54), because the bank's PCA did not include it.
- **Time of day:** hours 0–7 (counted from the first transaction) have low volume, most likely night, and much higher fraud rates: 1.36% in hour 2, about 8× the 0.17% average, and 1.03% in hour 4. This rests on two nights of data.
- **Strongest single features** (AUC of each feature used alone as a score): `V14` 0.955, `V12` 0.939, `V4` 0.936, `V11` 0.920, `V10` 0.917.

### 3. Features

- `Amount` → `log1p(Amount)`. This helps logistic regression and makes no difference to tree models.
- Raw `Time` dropped. Replaced by hour of day, encoded as `hour_sin` and `hour_cos` so that hour 23 and hour 0 sit next to each other.
- No PCA and no feature removal.

### 4. Evaluation plan (written before training any model)

- **Model selection metric:** PR-AUC (average precision). Only the highest-scored transactions get reviewed, so what matters is how clean the top of the ranking is. ROC-AUC is reported alongside it.
- **Model comparison:** 5-fold stratified cross-validation on the training set. Scaling and SMOTE run inside the pipeline, so they are refit on each training fold.
- **Threshold:** chosen on out-of-fold predictions to minimise total cost, where a missed fraud costs its amount and a false alarm costs 5 (an assumed review cost).
- **Test set:** used once, for the final model only.

### 5. Model comparison (5-fold CV on the training set)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic regression | 0.754 | 0.978 |
| Logistic regression, class weights | 0.738 | 0.978 |
| Logistic regression + SMOTE | 0.738 | 0.978 |
| XGBoost, default settings | 0.435 | 0.789 |
| **XGBoost, `base_score=0.5`** | **0.845** | 0.979 |
| XGBoost, `scale_pos_weight` ≈ 600 | 0.842 | 0.980 |
| XGBoost + SMOTE | 0.843 | 0.977 |

Baselines: random guessing gives a PR-AUC equal to the fraud rate (about 0.0017).

**Findings**

- **Resampling did not help.** SMOTE and class weighting gave no PR-AUC gain for either model family. They mostly shift predicted probabilities upward, which moves the best threshold without improving the ranking.
- **XGBoost beats logistic regression** (0.845 vs 0.754 PR-AUC). ROC-AUC barely separates them, which is why it was not used to choose.
- **A pitfall with XGBoost 2.x and later.** With default settings, XGBoost scored only 0.435. Since version 2.0 it estimates the starting prediction (`base_score`) from the labels, here about 0.0017. At that starting point each row's hessian is roughly 0.0017, so the default `min_child_weight=1` blocks any leaf with fewer than about 600 rows, and the trees cannot isolate small groups of frauds. Setting `base_score=0.5` (the pre-2.0 default) restored performance to 0.845. Class weighting and SMOTE also hide the problem, which could easily be mistaken for evidence that resampling helps.
- **Chosen model:** XGBoost with `base_score=0.5`. It ties for the best score, is the simplest (no resampling or weighting), and its probabilities are not inflated.

### 6. Threshold selection

Cost was computed for 99 thresholds (0.01–0.99) on the out-of-fold predictions:

| Threshold | Total cost (training, out-of-fold) |
|---|---|
| Flag nothing (no model) | 43,825 |
| 0.50 (default) | 12,337 |
| **0.07 (chosen)** | **10,927** |

At 0.07 the model caught 314 of 378 training frauds with 40 false alarms. The cost curve is flat between about 0.1 and 0.5, because XGBoost pushes most probabilities close to 0 or 1.

<!-- Model explanation: add the top features by XGBoost gain importance here and compare them with the EDA ranking (V14, V12, V4, V11, V10). -->

## Limitations

- **Two days of data.** The time-of-day pattern rests on two nights.
- **Small test set of frauds.** With 95 test frauds, the true recall could plausibly lie anywhere from about 68% to 85%.
- **Assumed review cost.** The threshold depends on the cost of 5 per false alarm. A higher review cost would move the threshold up.
- **Random split, not a time-based one.** A deployed model only ever scores future transactions. A train-on-earlier, test-on-later split would be more realistic.
- **Hour of day is relative.** `Time` counts from the first transaction, so the hour feature is "hours since the start, wrapped every 24 hours", not clock time.
- **Anonymised features.** `V1`–`V28` cannot be interpreted in business terms.

## Next steps

- Explain predictions with SHAP and compare them with the EDA feature ranking.
- Re-run the evaluation with a time-based split.
- Tune XGBoost hyperparameters inside cross-validation.
- Run a sensitivity analysis of the threshold across review costs from 1 to 50.
- Check probability calibration.

## Earlier experiments: unsupervised detection

<!-- Delete this section if these notebooks are no longer in the repository. -->

Before the supervised pipeline, two unsupervised approaches were tried:

- **KMeans (k = 2) on scaled features:** performed poorly, because frauds do not form a separate cluster.
- **Autoencoder trained on normal transactions only,** flagging transactions with high reconstruction error: fraud recall 0.60, precision 0.21, F1 0.31.

These were evaluated with a different setup, so they are not directly comparable with the results above. The supervised model's much higher precision at a similar or better recall is why it became the main approach.

## How to run

```bash
git clone https://github.com/your-username/CreditCardAnomaly.git
cd CreditCardAnomaly
pip install pandas numpy scikit-learn imbalanced-learn "xgboost>=2.0" matplotlib
```

1. Download `creditcard.csv` from Kaggle into the project folder.
2. Open `CreditCardAnamoly.ipynb` and choose Restart and Run All.

Tested with Python 3.10 and XGBoost 3.2.0. The XGBoost version matters: the `base_score` behaviour described above applies from version 2.0 onward.