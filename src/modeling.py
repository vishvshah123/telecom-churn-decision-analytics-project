"""Model selection, calibration-ready scoring, and persistence."""
import json, joblib, pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from .features import model_frame

def build_pipeline(X, estimator=None):
    numeric = X.select_dtypes(include="number").columns.tolist(); categorical = [c for c in X if c not in numeric]
    prep = ColumnTransformer([("num", Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]), numeric), ("cat", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),categorical)])
    return Pipeline([("preprocess",prep),("model",estimator if estimator is not None else LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42))])

def benchmark_models(df):
    X,y=model_frame(df),df.Churn; cv=StratifiedKFold(5,shuffle=True,random_state=42); candidates={"Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42),"Random Forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=1)}; rows=[]
    for name, est in candidates.items():
        scores=cross_validate(build_pipeline(X,est),X,y,cv=cv,scoring=["roc_auc","precision","recall","f1","accuracy"],n_jobs=1)
        rows.append({"model":name, **{k[5:]:round(v.mean(),3) for k,v in scores.items() if k.startswith("test_")}})
    return pd.DataFrame(rows).sort_values("roc_auc",ascending=False)

def train_and_evaluate(df, model_path: Path, metrics_path: Path):
    X,y=model_frame(df),df.Churn; X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=42); pipe=build_pipeline(X_train); pipe.fit(X_train,y_train); p=pipe.predict_proba(X_test)[:,1]; pred=(p>=.5).astype(int)
    metrics={"roc_auc":round(roc_auc_score(y_test,p),3),"accuracy":round(accuracy_score(y_test,pred),3),"precision":round(precision_score(y_test,pred),3),"recall":round(recall_score(y_test,pred),3),"f1":round(f1_score(y_test,pred),3),"test_rows":len(y_test)}
    model_path.parent.mkdir(exist_ok=True); metrics_path.parent.mkdir(exist_ok=True); joblib.dump(pipe,model_path); metrics_path.write_text(json.dumps(metrics,indent=2)); return pipe,metrics



