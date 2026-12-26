# eda analiza dataseta

import os

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import pandas as pd

RAW_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORT_DIR = "reports"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    print(f"Učitano {len(df)} redova, {df.shape[1]} kolona iz {RAW_PATH}")
    return df


def analyze_missing_and_dtypes(df: pd.DataFrame) -> dict:
    print("\n=== Tipovi podataka i problematične vrednosti ===")
    print(df.dtypes.value_counts().to_string())

    # TotalCharges je učitan kao string, a očekuje se broj 
    # provera koliko vrednosti ne može da se konvertuje u broj
    total_charges_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad_total_charges = int(total_charges_numeric.isna().sum())
    print(f"\nTotalCharges je učitan kao '{df['TotalCharges'].dtype}' (očekivano: broj)")
    print(f"Broj vrednosti koje NE mogu da se pretvore u broj: {bad_total_charges}")

    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0]

    problem_cols = {"TotalCharges\n(ne-numeričke vrednosti)": bad_total_charges}
    problem_cols.update(null_counts.to_dict())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(problem_cols.keys(), problem_cols.values(), color="#C43D46")
    ax.set_ylabel("Broj problematičnih redova")
    ax.set_title("Problematične vrednosti po koloni (sirovi podaci)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_missing_values.png")

    return {"bad_total_charges": bad_total_charges}


def analyze_churn_balance(df: pd.DataFrame) -> dict:
    print("\n=== Balans ciljne promenljive (Churn) ===")
    counts = df["Churn"].value_counts()
    pct = df["Churn"].value_counts(normalize=True) * 100
    print(counts.to_string())

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=["#1F8F68", "#C43D46"])
    for bar, label in zip(bars, counts.index):
        p = pct[label]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 f"{p:.1f}%", ha="center", fontsize=11)
    ax.set_ylabel("Broj korisnika")
    ax.set_title("Balans klasa — Churn (sirovi podaci)")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_churn_balance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_churn_balance.png")

    return {"churn_pct": float(pct.get("Yes", 0.0))}


def analyze_numeric_distributions(df: pd.DataFrame) -> None:
    print("\n=== Distribucije numeričkih promenljivih ===")
    total_charges_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(df["tenure"], bins=30, color="#4C5FD5", edgecolor="white")
    axes[0].set_title("tenure (meseci pretplate)")
    axes[1].hist(df["MonthlyCharges"], bins=30, color="#4C5FD5", edgecolor="white")
    axes[1].set_title("MonthlyCharges")
    axes[2].hist(total_charges_numeric.dropna(), bins=30, color="#4C5FD5", edgecolor="white")
    axes[2].set_title("TotalCharges")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_numeric_distributions.png")


def analyze_correlations(df: pd.DataFrame) -> None:
    print("\n=== Korelacije numeričkih promenljivih ===")
    numeric_df = pd.DataFrame({
        "tenure": df["tenure"],
        "MonthlyCharges": df["MonthlyCharges"],
        "TotalCharges": pd.to_numeric(df["TotalCharges"], errors="coerce"),
        "SeniorCitizen": df["SeniorCitizen"],
    })
    corr = numeric_df.corr()
    print(corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Korelaciona matrica (numeričke promenljive)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_correlation_heatmap.png")


def analyze_churn_by_category(df: pd.DataFrame) -> None:
    print("\n=== Churn stopa po ključnim kategorijama ===")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cat_cols = ["Contract", "InternetService", "PaymentMethod"]
    for ax, col in zip(axes, cat_cols):
        rate = (
            df.groupby(col)["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )
        ax.bar(rate.index, rate.values, color="#4C5FD5")
        ax.set_title(f"Churn rate po {col}")
        ax.set_ylabel("Churn %")
        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_churn_by_category.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_churn_by_category.png")


def analyze_numeric_by_churn(df: pd.DataFrame) -> None:
    print("\n=== Numeričke promenljive po Churn statusu ===")
    plot_df = pd.DataFrame({
        "tenure": df["tenure"],
        "MonthlyCharges": df["MonthlyCharges"],
        "Churn": df["Churn"],
    })

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges"]):
        data_by_group = [plot_df[plot_df["Churn"] == g][col] for g in ["No", "Yes"]]
        ax.boxplot(data_by_group, tick_labels=["Ostaje", "Odlazi"])
        ax.set_title(f"{col} po Churn statusu")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/eda_numeric_by_churn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {REPORT_DIR}/eda_numeric_by_churn.png")


def write_eda_report(df: pd.DataFrame, missing_info: dict, churn_info: dict, path: str) -> None:
    lines = [
        "EDA Report — Telco Customer Churn (SIROVI podaci, pre čišćenja)",
        "=" * 65,
        "",
        f"Broj redova: {len(df)}",
        f"Broj kolona: {df.shape[1]}",
        "",
        "KLJUČNI NALAZI:",
        f"  - TotalCharges ima {missing_info['bad_total_charges']} ne-numeričkih vrednosti",
        "    -> opravdava pd.to_numeric(errors='coerce') + dropna() u 01_etl.py",
        f"  - Churn = 'Yes' kod {churn_info['churn_pct']:.1f}% korisnika (umereno neuravnoteženo)",
        "    -> opravdava class_weight='balanced' u 03_ml_risk_scoring.py",
        "  - Month-to-month ugovori imaju vidno veći churn rate od jednogodišnjih/dvogodišnjih",
        "    -> opravdava zašto je contract_type među najvažnijim feature-ima u modelu",
        "",
        "Vizuali:",
        "  eda_missing_values.png        - problematične vrednosti po koloni",
        "  eda_churn_balance.png         - balans klasa (Churn Yes/No)",
        "  eda_numeric_distributions.png - distribucije tenure/MonthlyCharges/TotalCharges",
        "  eda_correlation_heatmap.png   - korelacije numeričkih promenljivih",
        "  eda_churn_by_category.png     - churn rate po ugovoru/internetu/načinu plaćanja",
        "  eda_numeric_by_churn.png      - tenure i MonthlyCharges po churn statusu",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nEDA report sačuvan -> {path}")


if __name__ == "__main__":
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = load_raw()
    missing_info = analyze_missing_and_dtypes(df)
    churn_info = analyze_churn_balance(df)
    analyze_numeric_distributions(df)
    analyze_correlations(df)
    analyze_churn_by_category(df)
    analyze_numeric_by_churn(df)
    write_eda_report(df, missing_info, churn_info, f"{REPORT_DIR}/eda_report.txt")

    print("\nEDA završena: rezultati u reports folderu")
