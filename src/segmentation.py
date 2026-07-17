"""Customer segmentation and persona assignment."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def segment_customers(df: pd.DataFrame, n_clusters=4) -> pd.DataFrame:
    result=df.copy(); cols=["tenure","MonthlyCharges","TotalCharges","ServiceCount","EngagementScore"]
    result["Segment"]=KMeans(n_clusters=n_clusters,n_init=20,random_state=42).fit_predict(StandardScaler().fit_transform(result[cols].fillna(0)))
    profile=result.groupby("Segment")[cols+["Churn"]].mean(); median_tenure=profile.tenure.median()
    result["Persona"]=result.Segment.map({i:("High-Value Loyalists" if row.tenure>median_tenure and row.Churn<profile.Churn.median() else "At-Risk Newcomers" if row.Churn>=profile.Churn.median() else "Value Seekers") for i,row in profile.iterrows()})
    return result

