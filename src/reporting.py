"""Turn segment evidence into executive-ready, action-oriented insights."""
from pathlib import Path
import pandas as pd

def _top(df, col):
    rates=df.groupby(col,observed=True).Churn.agg(["mean","size"]).sort_values("mean",ascending=False)
    name=rates.index[0]; return str(name), rates.iloc[0]["mean"], int(rates.iloc[0]["size"])

def write_actionable_insights(df: pd.DataFrame, path: Path) -> None:
    drivers=[("Contract","Migrate flexible-contract customers to value-anchored annual plans."),("TenureGroup","Deploy a 30/60/90-day onboarding and service-adoption journey."),("PaymentMethod","Offer a bill credit to move customers into automatic payment."),("InternetService","Audit experience quality and offer service recovery where required."),("TechSupport","Trial proactive technical support for at-risk households."),("OnlineSecurity","Bundle online-security education and protection."),("OnlineBackup","Use backup bundles to increase stickiness."),("DeviceProtection","Position device protection at renewal or support contacts."),("StreamingTV","Use entertainment bundles only when economics justify them."),("StreamingMovies","Use entertainment bundles only when economics justify them."),("SeniorCitizen","Route senior segments to assisted service channels."),("Partner","Design household offers around shared value and billing."),("Dependents","Emphasize reliability and family-plan benefits."),("PaperlessBilling","Test bill-clarity messaging for paperless customers."),("gender","Do not target by gender alone; validate equity and interaction effects."),("MultipleLines","Test multi-line bundle benefits against individual plan pricing."),("PhoneService","Investigate service-configuration friction before incentive spend."),("AutoPayment","Prioritize non-auto-pay customers for payment conversion."),("PremiumCustomer","Protect high-value customers with concierge retention."),("ServiceCount","Offer needs-based bundles, not blanket discounts."),("BundleScore","Review low-bundle customers for relevant add-on education."),("EngagementScore","Use engagement decline as an early-warning signal."),("HighRiskRule","Escalate rule-flagged customers to human retention outreach."),("EstimatedCLV","Rank interventions by expected save value, not probability alone."),("MonthlyCharges","Pair high bills with value proof or price-plan review.")]
    lines=["# Actionable retention insights", "", "Rates below are calculated from the current training dataset. Each statement is a decision hypothesis to validate through controlled retention experiments.", ""]
    for i,(feature,action) in enumerate(drivers,1):
        if feature not in df: continue
        segment,rate,count=_top(df,feature)
        lines += [f"{i}. **{feature}:** `{segment}` has the highest observed churn rate at **{rate:.1%}** across {count:,} customers. **Action:** {action}"]
    path.write_text("\n".join(lines),encoding="utf-8")
