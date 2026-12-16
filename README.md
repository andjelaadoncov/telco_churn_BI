# 📉 Customer Churn Prediction | Business Intelligence System

An end-to-end Business Intelligence (BI) and machine learning project for predicting customer churn in the telecommunications industry. The system combines data preprocessing, dimensional data warehousing, predictive analytics and interactive Power BI reporting to identify customers at risk of leaving and help retention teams prioritize their actions.

## Project Overview

Customer retention is a key challenge in the telecommunications industry. By combining customer demographics, subscription history, service usage and billing information, this project aims to:

- Estimate the likelihood of churn for individual customers.
- Segment customers into low-, medium- and high-risk groups.
- Identify the features most strongly associated with churn.
- Present actionable insights through an interactive Power BI dashboard.

## Dataset

The project uses the publicly available [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

| Dataset characteristic | Value |
| --- | ---: |
| Original customer records | 7,043 |
| Original columns | 21 |
| Churn rate | 26.5% |
| Customer records after preprocessing | 7,032 |

The dataset includes demographic information, subscription tenure, contract types, payment methods, telecommunications services and billing information. The target variable, `Churn`, indicates whether a customer left the provider.

## Technology Stack

- **Python:** pandas, NumPy, scikit-learn and Matplotlib
- **Database:** SQLite
- **Data modeling:** dimensional modeling (star schema)
- **Machine learning:** Random Forest and Logistic Regression
- **Data visualization:** Microsoft Power BI

## System Architecture

The system follows a five-stage BI pipeline:

```mermaid
flowchart LR
    A[Raw customer data] --> B[Exploratory data analysis]
    A --> C[ETL pipeline]
    B -. Informs preprocessing .-> C
    C --> D[SQLite data warehouse]
    D --> E[ML risk scoring]
    E -->|Write risk scores| D
    D --> F[Flat CSV export]
    F --> G[Power BI dashboard]
```

| Stage | Script | Purpose |
| --- | --- | --- |
| Exploratory Data Analysis | `00_eda.py` | Analyze distributions, churn patterns and data quality. |
| ETL | `01_etl.py` | Clean, transform and validate data. |
| Data Warehouse | `02_build_dwh.py` | Build the SQLite star schema. |
| Machine Learning | `03_ml_risk_scoring.py` | Train and evaluate models, calculate churn risk scores and update the warehouse. |
| Power BI Export | `04_export_flat_for_powerbi.py` | Join warehouse tables and export a flat CSV for visualization. |

### Data Preprocessing

The ETL pipeline converts `TotalCharges` to numeric values, removes 11 records with missing total charges, represents binary fields as 0/1, and checks for duplicate records, duplicate customer IDs and infinite values.

Feature engineering includes the calculation of average monthly spending (`AvgMonthlySpend = TotalCharges / tenure`) and a simulated subscription start date for the time dimension. The latter is derived for analytical purposes rather than obtained from actual customer registration records. The final dataset contains 7,032 records and 25 columns.

### Data Warehouse

The SQLite data warehouse uses a star schema consisting of a central fact table and four dimension tables:

- `fact_subscription` — subscription metrics, churn status and churn risk score
- `dim_customer` — customer demographics
- `dim_contract` — contract and payment information
- `dim_services` — subscribed telecommunications services
- `dim_time` — simulated subscription start date

The warehouse is populated in two passes: churn risk scores are initially set to NULL and are updated only after model scoring. Analytical views (`v_risk_distribution` and `v_churn_by_contract`) support direct SQL analysis.

## Machine Learning

A Random Forest classifier is used as the final predictive model, with Logistic Regression serving as the baseline.

The modeling workflow incorporates:

- A stratified 80/20 train-test split.
- Categorical encoders fitted on the training set and applied to the remaining data.
- Class weighting to address the imbalance between churned and retained customers.
- Hyperparameter optimization using `GridSearchCV` with 18 parameter combinations and five-fold stratified cross-validation.
- ROC-AUC as the optimization metric.

The selected Random Forest configuration uses 300 trees, a maximum depth of 10 and a minimum of four samples per leaf. Risk scores are generated using the model's predicted probabilities.

## Model Performance

The following results were obtained on the held-out test set:

| Metric | Random Forest | Logistic Regression |
| --- | ---: | ---: |
| Accuracy | **0.7484** | 0.7292 |
| Macro Recall | **0.7553** | 0.7533 |
| Macro F1-score | **0.7157** | 0.7022 |
| ROC-AUC | **0.8318** | 0.8256 |

Random Forest achieved a mean cross-validation ROC-AUC of **0.8425 ± 0.0042** and detected **77% of churned customers** in the test set.

The most influential features in the final model were contract type, subscription tenure, total charges, monthly charges and average monthly spending.

## Customer Risk Segmentation

Predicted churn scores are mapped into three risk categories for retention prioritization.

| Risk category | Score range | Customers | Share of customers | Observed churn rate |
| --- | --- | ---: | ---: | ---: |
| Low | Below 0.30 | 3,279 | 46.63% | 1.59% |
| Medium | 0.30 to below 0.70 | 2,175 | 30.93% | 29.15% |
| High | 0.70 or above | 1,578 | 22.44% | 74.97% |

These descriptive results show that the high-risk segment contains a substantially greater proportion of churned customers. The segmentation covers the full cleaned dataset, including training records, so these figures are not an independent test of predictive performance or probability calibration.

## Power BI Dashboard

The dashboard turns the model outputs into business-oriented insights, including:

- KPI cards displaying the customer count and average churn risk score.
- Distribution of customers across the three risk categories.
- A ranked list of the 20 customers with the highest predicted churn scores.
- Comparisons of subscription tenure and monthly charges across risk groups.

### Key Business Insights

- Customers on month-to-month contracts exhibited a churn rate of **42.7%**, compared with **2.8%** for customers on two-year contracts.
- Customers paying by electronic check exhibited a churn rate of **45.3%**.
- Customers who churned had a median subscription tenure of **10 months**, compared with **38 months** for retained customers.
- Higher monthly charges and shorter tenure were associated with higher churn risk.

These findings can help retention teams prioritize outreach and investigate opportunities to improve customer loyalty.

## Getting Started

### Prerequisites

- Python 3
- Microsoft Power BI Desktop (for dashboard visualization)

Install the Python dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib
```

SQLite is available through Python's built-in `sqlite3` module.

### Running the Pipeline

1. Download the dataset from the Kaggle link above (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).
2. Place the dataset in the input location expected by the project scripts.
3. Run the scripts in the following order from the appropriate project directory:

```bash
python 00_eda.py
python 01_etl.py
python 02_build_dwh.py
python 03_ml_risk_scoring.py
python 04_export_flat_for_powerbi.py
```

4. Open the Power BI report or import the generated flat CSV into Power BI Desktop to explore the results.

## Future Improvements

- Optimize risk thresholds according to retention costs and customer value, and assess probability calibration.
- Integrate additional data sources, such as customer complaints, support interactions and satisfaction surveys.
- Evaluate more advanced models such as XGBoost and LightGBM.
- Enable real-time risk scoring and automated dashboard refreshes.
