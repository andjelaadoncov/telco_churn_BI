# Data Warehouse (DWH) - star schema u SQLite bazu
import sqlite3

import pandas as pd

CLEAN_PATH = "data/telco_clean.csv"
DB_PATH = "dwh/dwh_telco.db"

SCHEMA_SQL = """
DROP TABLE IF EXISTS fact_subscription;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_contract;
DROP TABLE IF EXISTS dim_services;
DROP TABLE IF EXISTS dim_time;

CREATE TABLE dim_customer (
    customer_key   INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id    TEXT UNIQUE,
    gender         TEXT,
    senior_citizen INTEGER,
    partner        TEXT,
    dependents     TEXT
);

CREATE TABLE dim_contract (
    contract_key      INTEGER PRIMARY KEY AUTOINCREMENT,
    contract_type     TEXT,
    payment_method    TEXT,
    paperless_billing TEXT
);

CREATE TABLE dim_services (
    services_key     INTEGER PRIMARY KEY AUTOINCREMENT,
    internet_service TEXT,
    online_security  TEXT,
    tech_support     TEXT,
    streaming_tv     TEXT
);

CREATE TABLE dim_time (
    time_key     INTEGER PRIMARY KEY AUTOINCREMENT,
    signup_year  INTEGER,
    signup_month INTEGER
);

CREATE TABLE fact_subscription (
    fact_key         INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_key     INTEGER REFERENCES dim_customer(customer_key),
    contract_key     INTEGER REFERENCES dim_contract(contract_key),
    services_key     INTEGER REFERENCES dim_services(services_key),
    time_key         INTEGER REFERENCES dim_time(time_key),
    tenure           INTEGER,
    monthly_charges  REAL,
    total_charges    REAL,
    avg_monthly_spend REAL,
    churn            INTEGER,
    churn_risk_score REAL
);
"""


def build_dwh():
    df = pd.read_csv(CLEAN_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)

    # dim_customer: jedan red po korisniku
    dim_customer = df[["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]].drop_duplicates()
    dim_customer.columns = ["customer_id", "gender", "senior_citizen", "partner", "dependents"]
    dim_customer.to_sql("dim_customer", conn, if_exists="append", index=False)

    # dim_contract: jedinstvene kombinacije ugovora
    dim_contract = df[["Contract", "PaymentMethod", "PaperlessBilling"]].drop_duplicates().reset_index(drop=True)
    dim_contract.columns = ["contract_type", "payment_method", "paperless_billing"]
    dim_contract.to_sql("dim_contract", conn, if_exists="append", index=False)

    # dim_services: jedinstvene kombinacije usluga
    dim_services = df[["InternetService", "OnlineSecurity", "TechSupport", "StreamingTV"]].drop_duplicates().reset_index(drop=True)
    dim_services.columns = ["internet_service", "online_security", "tech_support", "streaming_tv"]
    dim_services.to_sql("dim_services", conn, if_exists="append", index=False)

    # dim_time: jedinstvene godina/mesec kombinacije
    dim_time = df[["SignupYear", "SignupMonth"]].drop_duplicates().reset_index(drop=True)
    dim_time.columns = ["signup_year", "signup_month"]
    dim_time.to_sql("dim_time", conn, if_exists="append", index=False)

    # učitavanje dimenzije nazad (sa surogat ključevima) za spajanje u fact tabelu
    dim_customer_db = pd.read_sql("SELECT * FROM dim_customer", conn)
    dim_contract_db = pd.read_sql("SELECT * FROM dim_contract", conn)
    dim_services_db = pd.read_sql("SELECT * FROM dim_services", conn)
    dim_time_db = pd.read_sql("SELECT * FROM dim_time", conn)

    fact = df.merge(dim_customer_db, left_on="customerID", right_on="customer_id")
    fact = fact.merge(
        dim_contract_db,
        left_on=["Contract", "PaymentMethod", "PaperlessBilling"],
        right_on=["contract_type", "payment_method", "paperless_billing"],
    )
    fact = fact.merge(
        dim_services_db,
        left_on=["InternetService", "OnlineSecurity", "TechSupport", "StreamingTV"],
        right_on=["internet_service", "online_security", "tech_support", "streaming_tv"],
    )
    fact = fact.merge(dim_time_db, left_on=["SignupYear", "SignupMonth"], right_on=["signup_year", "signup_month"])

    fact_final = fact[[
        "customer_key", "contract_key", "services_key", "time_key",
        "tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "Churn",
    ]].copy()
    fact_final.columns = [
        "customer_key", "contract_key", "services_key", "time_key",
        "tenure", "monthly_charges", "total_charges", "avg_monthly_spend", "churn",
    ]
    fact_final["churn_risk_score"] = None

    fact_final.to_sql("fact_subscription", conn, if_exists="append", index=False)
    conn.commit()

    create_views(conn)

    print(f"DWH kreiran: {DB_PATH}")
    print(f"  dim_customer:  {len(dim_customer)} redova")
    print(f"  dim_contract:  {len(dim_contract)} redova (dedupovano)")
    print(f"  dim_services:  {len(dim_services)} redova (dedupovano)")
    print(f"  dim_time:      {len(dim_time)} redova (dedupovano)")
    print(f"  fact_subscription: {len(fact_final)} redova")

    conn.close()

def create_views(conn):
    # analitički VIEW-ovi za analizu rizika od odustajanja i churn-a po tipu ugovora i uslugama

    conn.executescript("""
    DROP VIEW IF EXISTS v_risk_distribution;
    CREATE VIEW v_risk_distribution AS
    SELECT
        CASE
            WHEN churn_risk_score < 0.3 THEN 'Low'
            WHEN churn_risk_score < 0.7 THEN 'Medium'
            ELSE 'High'
        END AS risk_category,
        COUNT(*) AS customer_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM fact_subscription), 2) AS percentage,
        ROUND(AVG(churn_risk_score), 4) AS avg_risk_score_in_group
    FROM fact_subscription
    WHERE churn_risk_score IS NOT NULL
    GROUP BY risk_category
    ORDER BY MIN(churn_risk_score);

    DROP VIEW IF EXISTS v_churn_by_contract;
    CREATE VIEW v_churn_by_contract AS
    SELECT
        c.contract_type,
        COUNT(*) AS total_customers,
        SUM(f.churn) AS churned_customers,
        ROUND(AVG(f.churn) * 100.0, 2) AS churn_rate_pct,
        ROUND(AVG(f.churn_risk_score), 4) AS avg_risk_score
    FROM fact_subscription f
    JOIN dim_contract c ON f.contract_key = c.contract_key
    GROUP BY c.contract_type
    ORDER BY churn_rate_pct DESC;
    """)
    conn.commit()
    print("VIEW-ovi kreirani: v_risk_distribution, v_churn_by_contract")
    print("  (v_risk_distribution ce biti prazan dok se ne pokrene 03_ml_risk_scoring.py)")


if __name__ == "__main__":
    build_dwh()
