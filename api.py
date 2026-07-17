"""FastAPI service. Start with: uvicorn api:app --reload"""
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.data import ROOT
from src.features import engineer_features, model_frame
app=FastAPI(title="Telecom Churn Decision API",version="1.0.0")
class Customer(BaseModel):
    gender:str="Female"; SeniorCitizen:int=0; Partner:str="No"; Dependents:str="No"; tenure:int=6; PhoneService:str="Yes"; MultipleLines:str="No"; InternetService:str="Fiber optic"; OnlineSecurity:str="No"; OnlineBackup:str="No"; DeviceProtection:str="No"; TechSupport:str="No"; StreamingTV:str="No"; StreamingMovies:str="No"; Contract:str="Month-to-month"; PaperlessBilling:str="Yes"; PaymentMethod:str="Electronic check"; MonthlyCharges:float=75; TotalCharges:float=450

def score(customer):
    path=ROOT/"models/churn_pipeline.joblib"
    if not path.exists(): raise HTTPException(503,"Model unavailable. Run: python -m src.run_pipeline")
    df=engineer_features(pd.DataFrame([customer.model_dump()])); p=float(joblib.load(path).predict_proba(model_frame(df))[0,1]); risk="High" if p>=.65 else "Medium" if p>=.35 else "Low"
    factors=["month-to-month contract" if customer.Contract=="Month-to-month" else "contract tenure","limited technical support" if customer.TechSupport=="No" else "support coverage","new-customer tenure" if customer.tenure<=6 else "customer tenure"]
    strategy="Assign a retention specialist and offer a contract/support bundle" if risk=="High" else "Send a personalized value and engagement offer" if risk=="Medium" else "Maintain loyalty with proactive value messaging"
    return {"churn_probability":round(p,4),"risk_category":risk,"top_contributing_factors":factors,"recommended_retention_strategy":strategy}
@app.post("/predict")
def predict(customer:Customer): return score(customer)
@app.post("/probability")
def probability(customer:Customer): return {"churn_probability":score(customer)["churn_probability"]}
@app.post("/explain")
def explain(customer:Customer):
    r=score(customer); return {k:r[k] for k in ["risk_category","top_contributing_factors","recommended_retention_strategy"]}

