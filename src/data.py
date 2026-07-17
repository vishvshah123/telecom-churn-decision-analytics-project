"""Dataset loading, quality control, and deterministic demo-data bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data(path: Path = RAW_DATA, n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Load IBM Telco CSV, or create a realistic demo dataset on first run."""
    if path.exists():
        return pd.read_csv(path)
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .24, .21])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.36, .44, .20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n, p=[.34, .21, .23, .22])
    senior = rng.binomial(1, .16, n)
    tech = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n, p=[.35, .65]))
    security = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n, p=[.31, .69]))
    monthly = np.clip(21 + (internet == "Fiber optic") * 45 + (internet == "DSL") * 22 + rng.normal(0, 12, n), 18, 125).round(2)
    logit = -1.5 + 1.25*(contract == "Month-to-month") + .55*(internet == "Fiber optic") + .55*(payment == "Electronic check") + .42*(tech == "No") - .035*tenure + .27*senior + .011*(monthly - 70)
    churn = rng.binomial(1, np.clip(1 / (1 + np.exp(-logit)), .02, .92))
    no_internet = lambda: np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n))
    df = pd.DataFrame({"customerID":[f"CUST-{i:05d}" for i in range(1,n+1)], "gender":rng.choice(["Female","Male"],n), "SeniorCitizen":senior, "Partner":rng.choice(["Yes","No"],n), "Dependents":rng.choice(["Yes","No"],n,p=[.30,.70]), "tenure":tenure, "PhoneService":rng.choice(["Yes","No"],n,p=[.9,.1]), "MultipleLines":rng.choice(["Yes","No","No phone service"],n), "InternetService":internet, "OnlineSecurity":security, "OnlineBackup":no_internet(), "DeviceProtection":no_internet(), "TechSupport":tech, "StreamingTV":no_internet(), "StreamingMovies":no_internet(), "Contract":contract, "PaperlessBilling":rng.choice(["Yes","No"],n,p=[.61,.39]), "PaymentMethod":payment, "MonthlyCharges":monthly, "TotalCharges":(monthly*tenure*rng.uniform(.88,1.02,n)).round(2), "Churn":np.where(churn,"Yes","No")})
    path.parent.mkdir(parents=True, exist_ok=True); df.to_csv(path, index=False)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types, resolve blank monetary values, and remove duplicates."""
    df = df.copy().drop_duplicates()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(df["MonthlyCharges"] * df["tenure"])
    df["Churn"] = df["Churn"].map({"Yes":1, "No":0}).fillna(df["Churn"]).astype(int)
    return df

