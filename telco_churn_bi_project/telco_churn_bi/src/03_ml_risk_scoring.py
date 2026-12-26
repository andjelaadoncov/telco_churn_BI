# ML analitika i risk scoring: churn_risk_score (0-1)

import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score,
    ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

DB_PATH = "dwh/dwh_telco.db"
EXPORT_DIR = "exports"
REPORT_DIR = "reports"
REPORT_PATH = f"{REPORT_DIR}/ml_report.txt"
CM_PATH = f"{REPORT_DIR}/confusion_matrix.png"
ROC_PATH = f"{REPORT_DIR}/roc_curve.png"

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "avg_monthly_spend"]
CATEGORICAL_FEATURES = ["contract_type", "payment_method", "internet_service", "online_security", "tech_support"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Hiperparametri za Random Forest (GridSearchCV)
PARAM_GRID = {
    "n_estimators": [200, 300],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 2, 4],
}


def load_modeling_table(conn) -> pd.DataFrame:
    fact = pd.read_sql("SELECT * FROM fact_subscription", conn)
    dim_contract = pd.read_sql("SELECT * FROM dim_contract", conn)
    dim_services = pd.read_sql("SELECT * FROM dim_services", conn)

    data = fact.merge(dim_contract, on="contract_key").merge(dim_services, on="services_key")
    return data


def fit_encoders(train_df: pd.DataFrame) -> dict:
    # enkodiranje kategorijskih feature-a (trening skup, LabelEncoder)
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        le.fit(train_df[col])
        encoders[col] = le
    return encoders


def apply_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = encoders[col].transform(X[col])
    return X


def tune_and_train(X_train, y_train):
    # 5-fold cross-validation + GridSearchCV pretraga hiperparametara za Random Forest
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_model = RandomForestClassifier(random_state=42, class_weight="balanced")

    n_combos = len(PARAM_GRID["n_estimators"]) * len(PARAM_GRID["max_depth"]) * len(PARAM_GRID["min_samples_leaf"])
    print(f"=== GridSearchCV pretraga hiperparametara (5-fold CV, {n_combos} kombinacija) ===")

    grid_search = GridSearchCV(base_model, PARAM_GRID, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_idx = grid_search.best_index_
    cv_mean = grid_search.cv_results_["mean_test_score"][best_idx]
    cv_std = grid_search.cv_results_["std_test_score"][best_idx]

    print(f"Najbolji hiperparametri: {grid_search.best_params_}")
    print(f"Cross-validation ROC-AUC (5-fold, trening skup): {cv_mean:.4f} ± {cv_std:.4f}\n")

    return grid_search.best_estimator_, grid_search.best_params_, cv_mean, cv_std


def train_baseline(X_train, y_train, X_test, y_test) -> dict:
    # Logistic Regression kao baseline model za poredjenje
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
    ])
    baseline.fit(X_train, y_train)

    pred = baseline.predict(X_test)
    proba = baseline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print("=== Baseline (Logistic Regression) - samo za poređenje ===")
    for k, v in metrics.items():
        print(f"  {k:<20} {v:.4f}")
    print()
    return metrics


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba_test = model.predict_proba(X_test)[:, 1]

    print("=== Evaluacija finalnog modela (Random Forest) na test skupu (20%) ===")
    print(classification_report(y_test, y_pred, target_names=["Ostaje", "Odlazi"]))

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba_test),
    }
    print("=== Dodatne metrike (macro/weighted proseci) ===")
    for k, v in metrics.items():
        print(f"  {k:<20} {v:.4f}")
    print()

    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("=== Značaj feature-a (za diskusiju u seminarskom) ===")
    print(importances.round(3).to_string(), "\n")

    os.makedirs(REPORT_DIR, exist_ok=True)
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_proba_test)

    return metrics, importances


def plot_confusion_matrix(y_test, y_pred) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Ostaje", "Odlazi"], cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title("Confusion Matrix — Churn klasifikacija")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {CM_PATH}")


def plot_roc_curve(y_test, y_proba_test) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba_test, name="Random Forest", ax=ax)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Nasumično pogađanje")
    ax.set_title("ROC kriva — Churn Risk model")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROC_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sačuvano: {ROC_PATH}")


def write_ml_report(
    metrics: dict, importances: pd.Series, high_risk_pct: float,
    best_params: dict, cv_mean: float, cv_std: float, baseline_metrics: dict,
    path: str,
) -> None:
    lines = [
        "ML Report — Telco Churn Risk Scoring (Random Forest)",
        "=" * 55,
        "",
        "HYPERPARAMETER TUNING (GridSearchCV, 5-fold cross-validation):",
        f"  Najbolji parametri: {best_params}",
        f"  CV ROC-AUC (trening skup): {cv_mean:.4f} ± {cv_std:.4f}",
        "",
        "METRIKE FINALNOG MODELA (na test skupu, 20% podataka):",
    ]
    for k, v in metrics.items():
        lines.append(f"  {k:<20} {v:.4f}")
    lines += ["", "ZNAČAJ FEATURE-A:"]
    for fname, imp in importances.items():
        lines.append(f"  {fname:<25} {imp:.4f}")
    lines += [
        "",
        "BASELINE POREĐENJE (Logistic Regression):",
    ]
    for k, v in baseline_metrics.items():
        lines.append(f"  {k:<20} {v:.4f}")
    lines += [
        "",
        f"Udeo korisnika u 'High' riziku (ceo dataset): {high_risk_pct:.1%}",
        "",
        "Vizuali: confusion_matrix.png, roc_curve.png",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"ML report sačuvan -> {path}")

# pisanje churn_risk_score nazad u DWH (fact_subscription.churn_risk_score)
def write_back_to_dwh(conn, scored: pd.DataFrame):
    scored[["fact_key", "churn_risk_score"]].to_sql("tmp_scores", conn, if_exists="replace", index=False)
    conn.execute("""
        UPDATE fact_subscription
        SET churn_risk_score = (
            SELECT churn_risk_score FROM tmp_scores WHERE tmp_scores.fact_key = fact_subscription.fact_key
        )
    """)
    conn.execute("DROP TABLE tmp_scores")
    conn.commit()


def export_for_powerbi(conn):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    tables = ["fact_subscription", "dim_customer", "dim_contract", "dim_services", "dim_time"]
    for table in tables:
        pd.read_sql(f"SELECT * FROM {table}", conn).to_csv(f"{EXPORT_DIR}/{table}.csv", index=False)
    print(f"CSV-ovi izvezeni u {EXPORT_DIR}/ ({', '.join(tables)})")


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)

    data = load_modeling_table(conn)

    # podela na trening/test PRE enkodiranja
    train_df, test_df = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["churn"]
    )
    encoders = fit_encoders(train_df)
    X_train = apply_encoders(train_df, encoders)
    X_test = apply_encoders(test_df, encoders)
    y_train = train_df["churn"]
    y_test = test_df["churn"]

    model, best_params, cv_mean, cv_std = tune_and_train(X_train, y_train)
    baseline_metrics = train_baseline(X_train, y_train, X_test, y_test)
    metrics, importances = evaluate_model(model, X_test, y_test)

    # risk score za ceo dataset, enkodiran istim mapama iz treninga
    X_full = apply_encoders(data, encoders)
    data["churn_risk_score"] = model.predict_proba(X_full)[:, 1].round(4)
    data["risk_category"] = pd.cut(
        data["churn_risk_score"], bins=[0, 0.3, 0.7, 1.0],
        labels=["Low", "Medium", "High"], include_lowest=True,
    )

    write_back_to_dwh(conn, data)
    export_for_powerbi(conn)

    high_risk = (data["risk_category"] == "High").mean()
    print(f"\nUdeo korisnika u 'High' riziku od odliva: {high_risk:.1%}")

    write_ml_report(metrics, importances, high_risk, best_params, cv_mean, cv_std, baseline_metrics, REPORT_PATH)
    conn.close()
