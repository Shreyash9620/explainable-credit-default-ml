# Beyond the Black Box: Explainable ML for Credit-Default Prediction

**Can a lender use modern machine learning to predict credit-card default more accurately *and* still explain every decision?**
This project benchmarks a logistic-regression scorecard against Random Forest and XGBoost, turns probabilities into cost-optimal lending decisions, and explains the model with SHAP, including how stable those explanations are and whether they are fair across groups.

Built from my MSc Business Analytics dissertation (Queen's University Belfast).

![ROC and calibration](figures/02_roc_and_calibration.png)

## Key results (held-out test set, 6,000 clients)

| Model | ROC-AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|
| Logistic regression (scorecard baseline) | 0.762 | 0.522 | 0.423 | 0.139 |
| Random forest | 0.787 | 0.573 | 0.440 | 0.133 |
| **XGBoost (tuned)** | **0.792** | **0.581** | **0.448** | **0.131** |

* **Better decisions, not just better scores:** with a 5:1 cost of a missed default versus a rejected good client, the cost-optimal cut-off is **0.16** (not 0.50). Defaults caught rise from **36% to 80%** and expected cost falls by about **27%**.
* **Explanations you can trust:** SHAP feature rankings stay stable across bootstrap retrains (Spearman ρ ≈ 0.86). Recent repayment delay, number of late months and maximum delay drive risk, and higher credit limits reduce it, which is consistent with lending logic.
* **Fairness checked:** approval-rate ratios stay above the four-fifths rule for sex (0.87) and age groups (lowest 0.82, for 45+), which is flagged for monitoring.
* **Honest findings:** the tuned model was already well calibrated (ECE ≈ 0.009), so isotonic calibration added nothing. The payment-to-bill ratio did not behave as expected and is flagged for review.

## What's inside

| Step | Method |
|---|---|
| Data quality | Missing and duplicate checks, consolidation of undocumented category codes |
| Feature engineering | Credit utilisation (recent and average), payment-to-bill ratio, months late, maximum delay, repayment-trend slope ([`src/features.py`](src/features.py)) |
| Modelling | Logistic regression, random forest, XGBoost with randomised hyperparameter search |
| Class imbalance | None vs class weights vs SMOTE (training folds only, no leakage) |
| Evaluation | ROC-AUC, PR-AUC, KS, Brier score, expected calibration error, recall, precision, F1 |
| Calibration | Isotonic calibration on a separate validation set |
| Decision layer | Cost-sensitive threshold chosen on validation, with cost-ratio sensitivity |
| Explainability | SHAP summary and dependence plots, bootstrap stability, direction checks |
| Fairness | Approval rate, recall and false-reject rate by sex and age; four-fifths rule |

## Figures

| | |
|---|---|
| ![Class balance](figures/01_class_balance_and_pay0.png) | ![Cost threshold](figures/03_cost_threshold.png) |
| ![SHAP summary](figures/04_shap_summary.png) | ![SHAP dependence](figures/05_shap_dependence.png) |

## Run it

```bash
git clone https://github.com/Shreyash9620/explainable-credit-default-ml.git
cd explainable-credit-default-ml
pip install -r requirements.txt
jupyter notebook notebooks/credit_default_explainable_ml.ipynb
```
The notebook runs end to end in about a minute on a laptop. Results are saved to `figures/results_summary.json`.

## Repository structure
```
├── data/            UCI Default of Credit Card Clients dataset + source note
├── figures/         Charts produced by the notebook + results_summary.json
├── notebooks/       credit_default_explainable_ml.ipynb (full analysis)
├── src/features.py  Reusable cleaning and feature-engineering functions
└── requirements.txt
```

## Data
Yeh, I-C. & Lien, C-H. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository (CC BY 4.0): 30,000 Taiwanese credit-card clients, 23 predictors, default in the following month.

## Author
**Shreyash Prajapati**: Data Scientist (credit risk and ML) · [LinkedIn](https://www.linkedin.com/in/shreyashprajapati/) · shreyashprajapati9441@gmail.com
