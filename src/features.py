"""Feature engineering built around retention decisions."""
import numpy as np
import pandas as pd
SERVICES = ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["AverageMonthlySpend"] = np.where(df.tenure > 0, df.TotalCharges / df.tenure, df.MonthlyCharges)
    df["EstimatedCLV"] = df.MonthlyCharges * np.maximum(12, df.tenure)
    df["TenureGroup"] = pd.cut(df.tenure, [-1,6,12,24,48,100], labels=["0-6m","7-12m","1-2y","2-4y","4y+"])
    df["ServiceCount"] = sum((df[c] == "Yes").astype(int) for c in SERVICES)
    df["PremiumCustomer"] = ((df.MonthlyCharges >= df.MonthlyCharges.median()) & (df.InternetService == "Fiber optic")).astype(int)
    df["AutoPayment"] = df.PaymentMethod.str.contains("automatic", case=False, na=False).astype(int)
    df["ContractDuration"] = df.Contract.map({"Month-to-month":"Flexible","One year":"Annual","Two year":"Multi-year"})
    df["BundleScore"] = df.ServiceCount + df.PremiumCustomer
    df["EngagementScore"] = df.ServiceCount + (df.tenure/12).clip(upper=6)
    df["HighRiskRule"] = ((df.tenure <= 6) & (df.Contract == "Month-to-month") & (df.TechSupport == "No")).astype(int)
    return df

def model_frame(df):
    return df.drop(columns=[c for c in ["customerID","Churn","Segment","Persona","ChurnProbability","RiskCategory"] if c in df])

