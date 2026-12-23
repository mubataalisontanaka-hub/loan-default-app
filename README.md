# Loan Default Risk Prediction & Decision-Support Prototype

**Author:** Tanaka Alison Mubata  
**Cohort:** Ed-Tech Africa — Data Science & Analytics Programme (Batch 3)  
**Project:** Project 1 — End-to-End Machine Learning & Deployment  

* **Live Deployed App:** [Loan Default Risk Prototype](https://loan-default-app-bg5pvdqwpbktryzqb55p69.streamlit.app)
* **GitHub Repository:** [mubataalisontanaka-hub/loan-default-app](https://github.com/mubataalisontanaka-hub/loan-default-app)
* **Google Colab Notebook:** [Tanaka_Mubata_loan_default_analysis.ipynb](https://colab.research.google.com/drive/1zJxPj0f9E6LiAjWUUnNIFiv_pWDTKDnb)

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
| **Logistic Regression** | 0.5734 | 0.1643 | 0.6043 | 0.2584 | 0.6244 | 0.1843 | 25,152 | 19,049 | 2,453 | 3,746 |
| **Random Forest** | 0.7047 | 0.2325 | 0.6090 | 0.3365 | 0.7216 | 0.2971 | 31,741 | 12,460 | 2,424 | 3,775 |

**Justification for Selected Model:**  
**Random Forest** was selected as the best-performing model because it outperforms Logistic Regression across every ranking and thresholded metric—most notably achieving higher **ROC-AUC** (`0.7216` vs. `0.6244`), **PR-AUC** (`0.2971` vs. `0.1843`), and **F1-score** (`0.3365` vs. `0.2584`) by capturing non-linear patterns that linear boundaries miss. Because the dataset is imbalanced (~87.7% non-default), accuracy alone is misleading; Random Forest catches slightly more actual defaults (3,775 vs. 3,746, **Recall** `0.6090` vs. `0.6043`) while drastically reducing false positives (12,460 vs. 19,049), meaning far fewer creditworthy applicants would be unnecessarily flagged or denied. Logistic Regression is retained in the deployed app as an interpretable linear baseline for side-by-side comparison.

## 7. Application Description & Validation
The Streamlit application allows non-technical users to:
* Switch between the saved **Logistic Regression** and **Random Forest** pipelines.
* Adjust the **Classification Threshold** slider dynamically to reflect business risk appetite.
* Load built-in **Demo Examples** (Scenario A: Lower-Risk; Scenario B: Higher-Risk) or enter a custom applicant profile.
* Inspect the **Engineered Features** passed into the pipeline to verify finite, leak-free calculations.

### Verified Live App Test Runs
| Test Scenario | Threshold | Logistic Regression | Random Forest |
| :--- | :--- | :--- | :--- |
| **Scenario A (Lower-Risk)** | `0.50` | `23.23%` — `0 (Not Flagged)` | `39.83%` — `0 (Not Flagged)` |
| **Scenario B (Higher-Risk)** | `0.50` | `57.99%` — `1 (Flagged)` | `55.77%` — `1 (Flagged)` |
| **Scenario B (Threshold Flip)** | `0.60` | `57.99%` — `0 (Not Flagged)` | `55.77%` — `0 (Not Flagged)` |
| **Custom Borderline Profile** | `0.50` | `55.32%` — `1 (Flagged)` | `48.69%` — `0 (Not Flagged)` |

*Feature Inspector Check (Scenario B):* `job_tenure_share = 0.3333`, `income_per_exp_year = 316666.6667` (no `NaN` or `inf` values).

### Screenshots
## Screenshots & Validation Runs

| Scenario | Pipeline | Threshold | Key Output | Preview |
| :--- | :--- | :---: | :--- | :--- |
| Scenario A — Lower-Risk Profile | Random Forest (Comparison — Best) | `0.50` | `39.83%` — Lower Risk (`0`) | ![Scenario A Lower Risk](assets/scenario_a_lower_risk.png) |
| Scenario B — Higher-Risk / Flagged Profile | Random Forest (Comparison — Best) | `0.50` | `55.77%` — Flagged (`1`) | ![Scenario B Higher Risk](assets/scenario_b_higher_risk.png) |
| Threshold Flip Check | Random Forest (Comparison — Best) | `0.60` | `55.77%` — Lower Risk (`0`) | ![Threshold Flip 0.60](assets/threshold_flip_060.png) |
| Custom Borderline Profile | Logistic Regression (Primary Baseline) | `0.50` | `55.32%` — Flagged (`1`) | ![Custom Borderline Profile](assets/custom_borderline.png) |

## 8. Running the Project Locally
1. Clone the repository: `git clone https://github.com/mubataalisontanaka-hub/loan-default-app.git`
2. Enter the folder: `cd loan-default-app`
3. (Optional) Create and activate a virtual environment (Python 3.12 recommended):
   * `python -m venv venv`
   * `source venv/bin/activate` (Windows: `venv\Scripts\activate`)
4. Install dependencies: `pip install -r requirements.txt`
5. Run the Streamlit app: `streamlit run app.py`

## 9. Limitations & Future Improvements
* **Missing Credit Bureau Features:** Real-world underwriting relies on credit scores, repayment history, and debt-to-income ratios not present in this dataset.
* **Dataset Representativeness & Synthetic Traits:** EDA identified uniformly flat income/age distributions, tightly bounded `CURRENT_HOUSE_YRS` (10–14), and `Experience > (Age - 16)` anomalies, limiting real-world generalization.
* **Proxy-Bias & Fairness Risks:** Variables such as age, marital status, housing, profession, and location can act as proxies for protected attributes; predictions require human analyst oversight.
* **Academic / Prototype Scope:** Not a validated production credit-scoring system.
* **Future Work:** Add SHAP/feature-attribution explanations per applicant, align Colab and deployment Python versions (`3.12`), perform cross-validation and probability calibration, and evaluate fairness metrics across demographic groups.
