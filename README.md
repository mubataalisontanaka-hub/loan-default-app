# Loan Default Risk Prediction & Decision-Support Prototype

**Author:** Tanaka Alison Mubata  
**Cohort:** Ed-Tech Africa — Data Science & Analytics Programme (Batch 3)  
**Project:** Project 1 — End-to-End Machine Learning & Deployment  

* **Live Deployed App:** [Loan Default Risk Prototype](https://loan-default-app-bg5pvdqwpbktryzqb55p69.streamlit.app)
* **GitHub Repository:** [mubataalisontanaka-hub/loan-default-app](https://github.com/mubataalisontanaka-hub/loan-default-app)
* **Google Colab Notebook:** [loan_default_analysis.ipynb](https://colab.research.google.com/drive/1zJxPj0f9E6LiAjWUUnNIFiv_pWDTKDnb)

---

## 1. Problem Statement
Lending institutions face significant financial loss when approving loans for applicants who later default, while overly conservative rejection rules exclude creditworthy borrowers. This project delivers an interactive, reproducible machine learning prototype that estimates an applicant's probability of loan default from pre-decision profile data and flags borderline cases for human analyst review rather than automatic rejection.

## 2. Project Objectives
* Perform thorough data auditing, cleaning, exploratory data analysis (EDA), and visualization to identify key risk drivers.
* Engineer grounded, domain-relevant features without introducing data leakage.
* Train, evaluate, and compare multiple classification pipelines (Logistic Regression and Random Forest).
* Preserve preprocessing and model steps in serialized `.joblib` pipelines for identical inference outside the notebook.
* Deploy a user-friendly Streamlit web application with dynamic threshold controls, input validation, and clear risk explanations.

## 3. Dataset Description & Source
* **Source / File Link:** [CSE bank data project 1.csv (Google Drive)](https://drive.google.com/file/d/1ep8_8R8p24rTFTYLBlkatyJqFsD8qRUg/view?usp=sharing)
* **File:** `CSE bank data project 1.csv` (synthetic/anonymized loan applicant records; no personal banking data exposed)
* **Target Variable:** Binary loan default indicator (`0` = No Default, `1` = Default)
* **Test Set Distribution:** 50,400 rows (44,201 non-defaults / 87.7%, and 6,199 defaults / 12.30%)
* **Key Input Features:** Age, Annual Income, Work Experience, Current Job Tenure, Current House Tenure, Marital Status, House Ownership, Car Ownership, Profession, City, and State.

## 4. Project Methodology
1. **Business & Data Understanding:** Defined target, stakeholders, and key analytical questions.
2. **Data Cleaning & Preparation:** Checked missing values, duplicates, data types, and outliers.
3. **EDA & Visualization:** Explored distributions, correlations, and target relationships across numerical and categorical predictors.
4. **Feature Engineering:** Created grounded ratio features including `job_tenure_share` and `income_per_exp_year`, applied encoding/scaling inside scikit-learn pipelines fitted strictly on training data.
5. **Model Development & Evaluation:** Trained and compared **Logistic Regression** (baseline) and **Random Forest** (comparison) using a reproducible train-test split and `class_weight="balanced"`.
6. **Model Saving & Deployment:** Exported full pipelines (`models/logreg_full_pipeline.joblib`, `models/rf_full_pipeline.joblib`) and deployed the interactive frontend on Streamlit Community Cloud.

## 5. Tools & Technologies
* **Languages & Core Libraries:** Python, NumPy, Pandas, Scikit-Learn, Joblib
* **Visualization:** Matplotlib, Seaborn
* **Web App & Deployment:** Streamlit, Streamlit Community Cloud, GitHub
* **Environment Versions:**
  * *Colab (Training / Export):* Python `3.13.18`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`, `joblib 1.6.0`
  * *Streamlit Community Cloud (Deployment):* Python `3.12` (configured via Advanced Settings)

## 6. Model Evaluation Results & Selection

Evaluated on the 50,400-row held-out test set at a classification threshold of `0.50` (no-skill PR-AUC baseline = `0.1230`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | `0.5734` | `0.1643` | `0.6043` | `0.2584` | `0.6244` | `0.1843` | `25,152` | `19,049` | `2,45
