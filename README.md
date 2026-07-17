# Telecom Customer Churn Prediction — Decision Analytics

An end-to-end telecom retention project designed for portfolio review and Decision Analytics interviews. It moves beyond a churn score: it identifies high-risk, high-value customers, quantifies monthly revenue at risk, segments the base, and turns drivers into retention plays.

## Business objective
Reduce voluntary churn by prioritizing customers whose expected revenue at risk justifies intervention. Retention is typically cheaper than reacquisition; this project provides an auditable prioritization layer for marketing, care, and product teams.

**North-star KPI:** retained monthly recurring revenue. Supporting KPIs: churn rate, recall of churners, precision of offers, conversion uplift, save rate, and cost per save.

## Architecture
```mermaid
flowchart LR
A[IBM Telco CSV / deterministic demo data] --> B[Cleaning + feature engineering]
B --> C[Cross-validated models]
C --> D[Risk scoring + segmentation]
D --> E[Streamlit executive dashboard]
D --> F[FastAPI prediction service]
D --> G[Retention playbooks]
```

## Quick start
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.run_pipeline
streamlit run app.py
uvicorn api:app --reload
```

The pipeline will create a deterministic, realistic demo dataset if the IBM Telco file is not present. To use the IBM dataset, place it at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` and rerun. Generated data and models are ignored by Git.

## Repository map
- `src/data.py` — dataset bootstrap, data-quality handling
- `src/features.py` — CLV, tenure bands, service/bundle/engagement scores and risk rules
- `src/modeling.py` — leakage-safe preprocessing, 5-fold comparison, evaluation and model persistence
- `src/segmentation.py` — K-Means personas
- `src/run_pipeline.py` — reproducible production workflow
- `app.py` — interactive executive dashboard
- `api.py` — `/predict`, `/probability`, and `/explain` endpoints
- `reports/` — benchmark, scored customers, and metrics after training

## Modeling approach
Logistic Regression is the operational baseline because its probabilities and coefficients are explainable. Random Forest is benchmarked alongside it. Model choice is based chiefly on ROC-AUC, recall, and precision—not accuracy—because a majority-class baseline can look accurate while missing most churners. Preprocessing is fit inside a pipeline and evaluated using stratified cross-validation to prevent leakage.

For extended experimentation, `requirements.txt` includes XGBoost, LightGBM, CatBoost, SHAP, and the visualization stack. Add those candidates to `benchmark_models` only after verifying the baseline and business threshold.

## Decision playbook
| Signal | Interpretation | Recommended action |
|---|---|---|
| Month-to-month contract | Low switching friction | Offer annual migration credit + price lock |
| Tenure 0–6 months | Onboarding failure risk | 30/60/90-day activation journey |
| No technical support | Service friction unmanaged | Trial support bundle and proactive callback |
| Electronic check | Payment-friction proxy | Incentivize auto-pay conversion |
| Fiber optic + high charges | Value/quality sensitivity | Quality audit and premium-value review |
| High predicted risk + high CLV | Highest save-value opportunity | Assign retention specialist |

## EDA checklist
The project is structured to investigate missingness, duplicates, outliers, target distribution, tenure, contract, payment, internet, charges, seniority, family status, streaming, security, and support. For every chart, translate the observed segment rate into an owner, intervention, and KPI. Use `notebooks/01_churn_eda.ipynb` as the narrative analysis companion.

## Interview talk track
**30 seconds:** “I built a telecom churn decision system that combines leakage-safe ML with segmentation and revenue-at-risk prioritization. It supplies an executive dashboard and API, then converts each risk driver—such as contract flexibility or missing tech support—into a measurable retention action.”

**2 minutes:** “The business problem was not simply predicting churn; it was deciding whom to contact and what to offer. I cleaned type issues in TotalCharges, engineered tenure, CLV, bundle, payment, and engagement features, and used a pipeline to ensure imputation, scaling, and encoding were learned only from training folds. I compared interpretable Logistic Regression with Random Forest using stratified CV and selected on ROC-AUC plus recall/precision, because accuracy can hide a poor minority-class model. I then scored every customer, clustered personas, and exposed monthly revenue at risk in a Streamlit view. The API returns probability, risk tier, main drivers, and a recommended play. In production I would add time-based validation, drift monitoring, treatment-control experiments, calibrated thresholds based on offer cost, and feedback from actual save outcomes.”

## Production next steps
Add historical snapshots for time-based splits, cost-sensitive thresholds, calibration checks, SHAP/LIME explanation monitoring, fairness review, feature drift alerts, and randomized retention experiments to measure incremental saves rather than correlation.

