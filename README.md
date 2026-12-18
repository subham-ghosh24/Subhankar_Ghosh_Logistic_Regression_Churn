# Customer Churn Prediction using Logistic Regression

A binary classification project that predicts whether a telecom/subscription customer will **churn** (leave the company) and identifies the factors that drive churn. Built in Python (Google Colab) as an applied assignment for **Python for Data Analytics**, MBA Semester 3.

**Author:** Subhankar Ghosh

---

## Business Problem
Acquiring a new customer costs far more than retaining an existing one. The goal is to identify customers at risk of leaving *before* they go, and to understand which factors drive churn so that management can design targeted retention actions.

## Dataset
File: `subhankar_logistic_regression.xlsx` (sheet `Data`): **2,000 customer records, 7 columns**.

| Column | Type | Description |
|---|---|---|
| `customer_id` | Text | Unique customer identifier (not used as a feature) |
| `tenure_months` | Numeric | Number of months the customer has been with the company (1–72) |
| `monthly_charges` | Numeric | Monthly bill amount (typical range about 300–1,800) |
| `support_calls` | Numeric | Number of customer support calls (valid range 0–10) |
| `data_usage_gb` | Numeric | Monthly data usage in GB (about 1–100) |
| `contract_type` | Categorical | Monthly / One year / Two year |
| `churn` | **Target** | `Yes` = customer left, `No` = customer stayed |

**Class balance:** about 65% No and 35% Yes (mildly imbalanced).

### Data quality issues (the dataset is intentionally messy)
| Issue | How it was handled |
|---|---|
| 19 duplicate records | Removed |
| Missing values in `tenure_months`, `monthly_charges`, `contract_type` | Imputed inside the model pipeline (median for numeric, most frequent for categorical), fitted on training data only to avoid data leakage |
| Inconsistent `contract_type` spellings (`MONTHLY`, ` Monthly`, `one year`, ...) | Trimmed whitespace and standardised case |
| Impossible values (negative charges, negative support calls) | Set to missing, then imputed |
| Extreme outliers (charges above 13,000; support calls of 63–97) | Treated as data-entry errors, set to missing, then imputed |

## Approach
1. **Data inspection and cleaning** as described above.
2. **Exploratory data analysis:** churn distribution, numeric features vs churn, churn rate by contract type, correlation heatmap.
3. **Train/test split:** 80/20, stratified on the target.
4. **Preprocessing pipeline (scikit-learn):** median imputation + standardisation for numeric features; mode imputation + one-hot encoding for `contract_type`.
5. **Model:** Logistic Regression.
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve and 5-fold cross-validation. A `class_weight='balanced'` variant is also compared.
7. **Interpretation:** coefficients and odds ratios.

## Results
| Metric | Test set |
|---|---|
| Accuracy | 0.962 |
| Precision | 0.943 |
| Recall | 0.950 |
| F1-score | 0.946 |
| ROC-AUC | 0.992 |

5-fold cross-validation: mean accuracy **0.941**, mean ROC-AUC **0.986**, so the model generalises well.

### Key findings
- **Contract type** is the strongest protective factor. Churn rate is 46.6% on Monthly, 27.5% on One year and 13.4% on Two year contracts.
- **Longer tenure** greatly reduces churn risk.
- **Frequent support calls** are the strongest risk factor, an early-warning sign of dissatisfaction.
- **Higher monthly charges** increase churn risk.
- **Data usage** has only a weak effect.

### Recommendations
1. Encourage customers to move from monthly to annual or two-year plans.
2. Flag customers with repeated support calls and resolve their issues proactively.
3. Focus retention programmes on the first year of a customer's life.
4. Offer targeted loyalty discounts to high-bill customers.
5. Use the model's churn probability to prioritise the retention budget.

## Repository Structure
```
├── README.md
├── Subhankar_Ghosh_Logistic_Regression_Churn.ipynb   # Full analysis notebook
└── subhankar_logistic_regression.xlsx                # Dataset
```

## How to Run
**Google Colab (recommended)**
1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. Run the data-loading cell and upload `subhankar_logistic_regression.xlsx` when prompted.
3. Run all remaining cells (`Runtime → Run all`).

**Locally**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter
jupyter notebook Subhankar_Ghosh_Logistic_Regression_Churn.ipynb
```

## Tech Stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

## Limitations and Future Work
- Only five predictors are available; more variables (payment method, complaint resolution, competitor offers) could improve predictions.
- Logistic regression assumes linear effects on the log-odds; tree-based models (Decision Tree, Random Forest, Gradient Boosting) could be compared.
- The 0.5 probability cut-off can be tuned to the business cost of a missed churner versus an unnecessary retention offer.
- The model shows association, not causation.
