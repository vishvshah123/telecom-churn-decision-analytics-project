"""CLI production workflow. Run: python -m src.run_pipeline"""
from pathlib import Path
from .data import load_data, clean_data, ROOT
from .features import engineer_features, model_frame
from .modeling import benchmark_models, train_and_evaluate
from .segmentation import segment_customers
from .reporting import write_actionable_insights

def main():
    reports=ROOT/"reports"; models=ROOT/"models"; reports.mkdir(exist_ok=True); models.mkdir(exist_ok=True)
    df=engineer_features(clean_data(load_data())); df.to_csv(ROOT/"data/processed/telco_clean.csv",index=False)
    benchmark_models(df).to_csv(reports/"model_benchmark.csv",index=False)
    model,metrics=train_and_evaluate(df,models/"churn_pipeline.joblib",reports/"model_metrics.json")
    scored=segment_customers(df); scored["ChurnProbability"]=model.predict_proba(model_frame(scored))[:,1]; scored["RiskCategory"]=scored.ChurnProbability.map(lambda p:"High" if p>=.65 else "Medium" if p>=.35 else "Low"); scored.to_csv(reports/"scored_customers.csv",index=False); write_actionable_insights(scored,reports/"actionable_insights.md")
    print(f"Complete — ROC-AUC: {metrics['roc_auc']}; see reports/ and models/.")
if __name__ == "__main__": main()



