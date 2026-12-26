# spaja fact_subscription + sve dimenzije u jedan CSV, pogodan za upload u Power BI Service
# exports/telco_churn_powerbi.csv

import pandas as pd

EXPORT_DIR = "exports"
OUT_PATH = f"{EXPORT_DIR}/telco_churn_powerbi.csv"


def build_flat_export():
    fact = pd.read_csv(f"{EXPORT_DIR}/fact_subscription.csv")
    dim_customer = pd.read_csv(f"{EXPORT_DIR}/dim_customer.csv")
    dim_contract = pd.read_csv(f"{EXPORT_DIR}/dim_contract.csv")
    dim_services = pd.read_csv(f"{EXPORT_DIR}/dim_services.csv")
    dim_time = pd.read_csv(f"{EXPORT_DIR}/dim_time.csv")

    wide = (
        fact.merge(dim_customer, on="customer_key")
        .merge(dim_contract, on="contract_key")
        .merge(dim_services, on="services_key")
        .merge(dim_time, on="time_key")
    )

    # interni surogat ključevi ne trebaju Power BI-ju
    wide = wide.drop(columns=["fact_key", "customer_key", "contract_key", "services_key", "time_key"])

    wide["risk_category"] = pd.cut(
        wide["churn_risk_score"], bins=[0, 0.3, 0.7, 1.0],
        labels=["Low", "Medium", "High"], include_lowest=True,
    )

    wide = wide.rename(columns={
        "customer_id": "CustomerID", "gender": "Gender", "senior_citizen": "SeniorCitizen",
        "partner": "Partner", "dependents": "Dependents", "contract_type": "ContractType",
        "payment_method": "PaymentMethod", "paperless_billing": "PaperlessBilling",
        "internet_service": "InternetService", "online_security": "OnlineSecurity",
        "tech_support": "TechSupport", "streaming_tv": "StreamingTV",
        "signup_year": "SignupYear", "signup_month": "SignupMonth",
        "tenure": "Tenure", "monthly_charges": "MonthlyCharges", "total_charges": "TotalCharges",
        "avg_monthly_spend": "AvgMonthlySpend", "churn": "Churn",
        "churn_risk_score": "ChurnRiskScore", "risk_category": "RiskCategory",
    })
    wide["Churn"] = wide["Churn"].map({1: "Yes", 0: "No"})

    wide.to_csv(OUT_PATH, index=False)
    print(f"Spojen CSV sačuvan -> {OUT_PATH} ({len(wide)} redova)")
    print(f"Raspodela rizika: {wide['RiskCategory'].value_counts(normalize=True).round(3).to_dict()}")


if __name__ == "__main__":
    build_flat_export()
