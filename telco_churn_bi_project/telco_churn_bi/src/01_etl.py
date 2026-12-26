# Data Integration (ETL): čišćenje i priprema podataka za skladištenje i analizu

import numpy as np
import pandas as pd

RAW_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT_PATH = "data/telco_clean.csv"
REPORT_PATH = "data/etl_report.txt"


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Učitano {len(df)} redova, {df.shape[1]} kolona iz {path}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # TotalCharges dolazi kao string i ima 11 praznih vrednosti 
    # novi korisnici su sa tenure=0
    # pretvranje u numeričke vrednosti i uklanjanje redova bez TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    print(f"Izbačeno {before - len(df)} redova sa nedostajućim TotalCharges")

    # Churn i SeniorCitizen u jasniji format
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Dataset ne sadrži pravi datum prijave, samo tenure (broj meseci pretplate)
    # izveden datum prijave za pravljenje dim_time za Data Warehouse sloj
    reference_date = pd.Timestamp("2024-01-01")
    df["SignupDate"] = reference_date - pd.to_timedelta(df["tenure"] * 30, unit="D")
    df["SignupYear"] = df["SignupDate"].dt.year
    df["SignupMonth"] = df["SignupDate"].dt.month

    # prosečna mesečna potrošnja do sada
    df["AvgMonthlySpend"] = (df["TotalCharges"] / df["tenure"].replace(0, 1)).round(2)

    return df

def check_data_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # provera duplikata i Inf vrednosti
    stats = {}

    # dupli redovi (ceo red identičan)
    dupe_count = int(df.duplicated().sum())
    stats["duplicate_rows_removed"] = dupe_count
    if dupe_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Uklonjeno {dupe_count} potpuno duplih redova")
    else:
        print("Provereno: nema duplih redova")

    # dupli customerID jer oni ne trebaju da se ponavljaju
    id_dupe_count = int(df["customerID"].duplicated().sum())
    stats["duplicate_customer_ids"] = id_dupe_count
    if id_dupe_count > 0:
        print(f"UPOZORENJE: {id_dupe_count} duplih customerID vrednosti!")
    else:
        print("Provereno: nema duplih customerID vrednosti")

    # Inf vrednosti u numeričkim kolonama
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = int(np.isinf(df[numeric_cols]).sum().sum())
    stats["inf_values_found"] = inf_count
    if inf_count > 0:
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        before = len(df)
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)
        print(f"Pronađeno {inf_count} Inf vrednosti -> uklonjeno {before - len(df)} redova")
    else:
        print("Provereno: nema Inf vrednosti u numeričkim kolonama")

    return df, stats

def write_report(df: pd.DataFrame, quality_stats: dict, raw_row_count: int, path: str) -> None:
    lines = [
        "ETL Report — Telco Customer Churn",
        "=" * 50,
        "",
        f"Izvor: {RAW_PATH}",
        f"Učitano redova (sirovo): {raw_row_count}",
        f"Finalno redova (posle čišćenja): {len(df)}",
        f"Izbačeno redova ukupno: {raw_row_count - len(df)}",
        "",
        "Provere kvaliteta podataka:",
        f"  Dupli redovi uklonjeni: {quality_stats['duplicate_rows_removed']}",
        f"  Dupli customerID pronađeni: {quality_stats['duplicate_customer_ids']}",
        f"  Inf vrednosti pronađene: {quality_stats['inf_values_found']}",
        "",
        f"Churn rate: {df['Churn'].mean():.1%}",
        f"Broj kolona u finalnom skupu: {df.shape[1]}",
        f"Kolone: {', '.join(df.columns)}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"ETL report sačuvan -> {path}")


if __name__ == "__main__":
    df = load_raw(RAW_PATH)
    raw_row_count = len(df)

    df = clean(df)
    df = engineer_features(df)
    df, quality_stats = check_data_quality(df)

    df.to_csv(OUT_PATH, index=False)
    write_report(df, quality_stats, raw_row_count, REPORT_PATH)
    
    print(f"\nETL gotov -> {OUT_PATH}")
    print(f"Finalno: {len(df)} redova")
    print(f"Churn rate: {df['Churn'].mean():.1%}")
