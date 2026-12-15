# RiskRadar — Loan Approval Prediction using Machine Learning

> Flags high-risk loan applicants before they get approved.

An end-to-end supervised machine learning pipeline that predicts whether a loan application should be **approved or rejected**, built with **K-Nearest Neighbors, Logistic Regression and Naive Bayes**.

## Problem

A mid-sized Indian bank reviews hundreds of loan applications a day by hand. Manual checks are slow and inconsistent: good applicants get rejected (lost business) and risky ones get approved (financial loss). The goal is a model that screens each application from its personal, financial and credit details and flags it as approve or reject **before** final human verification.

## Dataset

`data/loan_approval_data.csv`: 1,000 applicants, 19 features plus the target `Loan_Approved` (Yes/No).

| Group | Features |
|---|---|
| Personal | Age, Gender, Marital_Status, Dependents, Education_Level |
| Employment | Employment_Status, Employer_Category |
| Financial | Applicant_Income, Coapplicant_Income, Savings, Collateral_Value, DTI_Ratio |
| Credit | Credit_Score, Existing_Loans |
| Loan | Loan_Amount, Loan_Term, Loan_Purpose, Property_Area |

About 5% of values are missing in most columns, and the classes are imbalanced (roughly 70% rejected / 30% approved).

## Pipeline

1. **Missing values**: mean imputation for numeric columns, most-frequent for categorical (`SimpleImputer`)
2. **EDA**: class balance, category counts, income distributions, box plots for outliers, credit score vs. approval
3. **Encoding**: `LabelEncoder` for binary columns, `OneHotEncoder` (drop first) for multi-class columns
4. **Correlation analysis**: heatmap and feature correlation with the target
5. **Train/test split** (80/20) and **feature scaling** (`StandardScaler`)
6. **Modeling**: Logistic Regression, KNN (k=5), Gaussian Naive Bayes
7. **Evaluation**: Precision, Recall, F1, Accuracy and confusion matrix
8. **Feature engineering**: squared terms for `Credit_Score` and `DTI_Ratio`, then retraining all three models

## Results (test set, 200 applicants)

**Baseline**

| Model | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.770 | 0.777 | 0.865 |
| KNN (k=5) | 0.627 | 0.525 | 0.571 | 0.760 |
| Naive Bayes | **0.804** | 0.738 | 0.769 | 0.865 |

**After feature engineering**

| Model | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.785 | **0.836** | **0.810** | **0.880** |
| KNN (k=5) | 0.673 | 0.574 | 0.619 | 0.785 |
| Naive Bayes | **0.811** | 0.705 | 0.754 | 0.860 |

**Takeaways**
- **Credit_Score** is by far the strongest signal (correlation ≈ 0.45 with approval).
- **Naive Bayes** gives the highest precision, which matters most when wrongly approving a risky applicant is the costliest mistake.
- Adding squared credit-score and DTI features lifted **Logistic Regression** to the best overall F1 (0.81) and accuracy (88%).
- KNN trails the others, likely because distance-based methods struggle with many one-hot encoded dimensions.

## Visuals

| Class balance | Credit score vs. approval |
|---|---|
| ![](images/class_balance.png) | ![](images/credit_score_vs_approval.png) |

![Box plots](images/boxplots_vs_approval.png)
![Correlation heatmap](images/correlation_heatmap.png)

## Run it yourself

```bash
git clone https://github.com/iamZaheer01/RiskRadar.git
cd RiskRadar
pip install -r requirements.txt
jupyter notebook credit_wise.ipynb
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## Future improvements

- Fit imputation and encoding inside a scikit-learn `Pipeline` after the split, to avoid data leakage
- Handle class imbalance (class weights or SMOTE)
- Tune hyperparameters with cross-validation (e.g. best `k` for KNN)
- Try tree-based models (Random Forest, XGBoost)
- Deploy as a simple web app (Streamlit)
