"""Executive Streamlit dashboard. Run: streamlit run app.py"""
import json
import pandas as pd
import streamlit as st
import plotly.express as px
from src.data import ROOT, load_data, clean_data
from src.features import engineer_features
st.set_page_config(page_title="Churn Command Center",page_icon="??",layout="wide")
st.title("Telecom Churn Command Center"); st.caption("Decision analytics for prioritizing retention investment")
path=ROOT/"reports/scored_customers.csv"; df=pd.read_csv(path) if path.exists() else engineer_features(clean_data(load_data()))
with st.sidebar:
    st.header("Customer filters"); contracts=st.multiselect("Contract",sorted(df.Contract.unique()),default=sorted(df.Contract.unique())); internet=st.multiselect("Internet service",sorted(df.InternetService.unique()),default=sorted(df.InternetService.unique())); max_tenure=st.slider("Maximum tenure",0,int(df.tenure.max()),int(df.tenure.max()))
f=df[df.Contract.isin(contracts)&df.InternetService.isin(internet)&(df.tenure<=max_tenure)]; probability=f.ChurnProbability if "ChurnProbability" in f else f.Churn
cols=st.columns(4); cols[0].metric("Customers",f"{len(f):,}"); cols[1].metric("Churn rate",f"{f.Churn.mean():.1%}"); cols[2].metric("Monthly revenue",f"${f.MonthlyCharges.sum():,.0f}"); cols[3].metric("Revenue at risk",f"${(f.MonthlyCharges*probability).sum():,.0f}")
left,right=st.columns(2)
with left: st.plotly_chart(px.bar(f.groupby("Contract",as_index=False).Churn.mean(),x="Contract",y="Churn",color="Churn",title="Churn rate by contract"),use_container_width=True)
with right: st.plotly_chart(px.box(f,x="Churn",y="MonthlyCharges",color="Churn",title="Monthly charges and churn"),use_container_width=True)
if "Persona" in f: st.plotly_chart(px.scatter(f,x="tenure",y="MonthlyCharges",color="Persona",size="TotalCharges",hover_data=["customerID"],title="Customer segments"),use_container_width=True)
st.subheader("Retention playbook"); st.dataframe(pd.DataFrame([{"Priority segment":"New month-to-month customers","Action":"90-day onboarding plus 12-month migration incentive"},{"Priority segment":"No tech support","Action":"Bundle free support with experience recovery"},{"Priority segment":"Electronic check","Action":"Offer bill credit for automatic payment"}]),hide_index=True,use_container_width=True)
metric=ROOT/"reports/model_metrics.json"
if metric.exists(): st.caption("Validated model metrics: "+json.dumps(json.loads(metric.read_text())))

