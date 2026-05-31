# ML Pipelines with Apache Airflow

Three production-style machine learning pipelines built as Apache Airflow DAGs. Each pipeline follows the same ETL-ML pattern: extract → transform → train → evaluate → predict → load. All pipelines run on a daily schedule and include a quality gate that sends an email alert when model performance drops below a defined threshold.

---

## Pipelines Overview

| DAG ID | Use Case | Algorithm | Input Data | Output |
|---|---|---|---|---|
| `anomaly_detection_pipeline` | Detect fraudulent/unusual transactions | Isolation Forest | `transaction_data.csv` | `output_anomaly_detection.csv` |
| `classification_pipeline` | Predict customer churn | Logistic Regression | `customer_data.csv` | `output_classification_prediction.csv` |
| `regression_pipeline` | Forecast sales from ad spend | Linear Regression | `sales_data.csv` | `output_regression_prediction.csv` |

---

## Architecture

All three DAGs share the same six-task chain:

```
extract_data → transform_data → train_model → evaluate_model → generate_predictions → load_results
```

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   extract_data   │────▶│  transform_data  │────▶│   train_model    │
│ CSV → Parquet    │     │  Drop nulls      │     │  Fit + save .pkl │
└──────────────────┘     └──────────────────┘     └────────┬─────────┘
                                                            │
┌──────────────────┐     ┌──────────────────┐     ┌────────▼─────────┐
│   load_results   │◀────│generate_predicts │◀────│  evaluate_model  │
│ Parquet → CSV    │     │ Score full data  │     │  Metrics + Alert │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### Design Decisions

- **XCom carries file paths, not DataFrames** — avoids XCom size limits on large datasets; only test indices and the Parquet path are passed between tasks.
- **CSV → Parquet at extract time** — downstream tasks read Parquet for faster I/O.
- **Model persisted to disk** — `train_model` saves a `.pkl` file so `evaluate_model` and `generate_predictions` can independently reload the same artifact.
- **Full-dataset scoring** — `generate_predictions` scores every row (not just the test split) so the output is operationally usable.

---

## Pipeline Details

### 1. Anomaly Detection Pipeline

**DAG ID:** `anomaly_detection_pipeline`  
**File:** `dag_anomaly_detection_pipeline.py`

Detects unusual transactions using an unsupervised Isolation Forest model. No labels required — the model learns the "normal" distribution and flags outliers.

**Input features:** `transaction_amount`, `transaction_frequency`  
**Output columns added:** `anomaly_flag` (1 = anomaly, 0 = normal), `anomaly_score` (lower = more anomalous)

**Quality gate:** Sends an alert email if the anomaly rate on the test set exceeds **10%**. A rate this high likely indicates data quality issues or a misconfigured `contamination` parameter.

**Key parameters:**
```python
IsolationForest(contamination=0.05, random_state=42)
# contamination=0.05 → model expects ~5% of training data to be anomalous
```

---

### 2. Classification Pipeline

**DAG ID:** `classification_pipeline`  
**File:** `dag_classification_pipeline.py`

Predicts customer churn (binary classification) using Logistic Regression. Scores all customers with a churn probability and a binary prediction label.

**Input features:** `tenure` (months as customer), `monthly_spend` (USD)  
**Target:** `churn` (0 = retained, 1 = churned)  
**Output columns added:** `churn_probability` (0–1 float), `churn_prediction` (binary 0/1)

**Quality gate:** Sends an alert email if model **accuracy drops below 0.80** on the held-out test set.

**Metrics reported:**
- Accuracy, Precision, Recall, F1 Score

---

### 3. Regression Pipeline

**DAG ID:** `regression_pipeline`  
**File:** `dag_regression_pipeline.py`

Forecasts sales revenue from advertising spend using Linear Regression.

**Input feature:** `advertising_spend` (USD)  
**Target:** `sales` (USD)  
**Output column added:** `predicted_sales` (continuous estimate)

**Quality gate:** Sends an alert email if **R² drops below 0.80** on the held-out test set.

**Metrics reported:**
- MAE, MSE, RMSE, R², MAPE

---

## Quality Gate Behavior

All three pipelines use a **non-blocking alert pattern**:

- If the quality threshold is breached, an HTML alert email is sent to the configured address.
- The pipeline **continues running** — downstream tasks are not stopped.
- This is a deliberate design choice: predictions are still generated for review, rather than producing no output at all.

> The original blocking behavior (`raise ValueError` to halt the DAG) is preserved in comments for reference.

---

## Project Structure

```
.
├── dag_anomaly_detection_pipeline.py
├── dag_classification_pipeline.py
├── dag_regression_pipeline.py
└── README.md
```

### Expected `/data` Volume Layout

The pipelines assume a shared volume mounted at `/data` inside the Airflow container:

```
/data/
├── transaction_data.csv          # Input for anomaly detection
├── customer_data.csv             # Input for classification
├── sales_data.csv                # Input for regression
├── anomaly_model.pkl             # Saved Isolation Forest model
├── classification_model.pkl      # Saved Logistic Regression model
├── regression_model.pkl          # Saved Linear Regression model
├── clean_data_anomaly.parquet    # Intermediate clean data (anomaly)
├── clean_data.parquet            # Intermediate clean data (classification/regression)
└── output/
    ├── output_anomaly_detection.csv
    ├── output_classification_prediction.csv
    └── output_regression_prediction.csv
```

---

## Requirements

```
apache-airflow>=2.7
pandas
scikit-learn
numpy
joblib
pyarrow        # for Parquet support
```

Install Python dependencies:

```bash
pip install apache-airflow pandas scikit-learn numpy joblib pyarrow
```

---

## Setup & Deployment

1. Place the DAG files in your Airflow `dags/` folder.
2. Mount a shared volume at `/data` accessible to the Airflow worker containers.
3. Place the input CSV files in `/data/` before triggering the DAGs.
4. Configure the SMTP connection in Airflow (`Admin → Connections → smtp_default`) for email alerts to work.
5. Trigger manually or let the `@daily` schedule run automatically.

---

## Input Data Schemas

**`transaction_data.csv`** (Anomaly Detection)

| Column | Type | Description |
|---|---|---|
| `transaction_amount` | float | Transaction value in USD |
| `transaction_frequency` | float | Number of transactions per month |

**`customer_data.csv`** (Classification)

| Column | Type | Description |
|---|---|---|
| `tenure` | int | Months as a customer |
| `monthly_spend` | float | Average monthly spend in USD |
| `churn` | int | Target label: 1 = churned, 0 = retained |

**`sales_data.csv`** (Regression)

| Column | Type | Description |
|---|---|---|
| `advertising_spend` | float | Ad spend in USD |
| `sales` | float | Resulting sales revenue in USD |

---

## Tech Stack

- **Orchestration:** Apache Airflow 2.x (TaskFlow API with `@task` decorators)
- **Data processing:** pandas
- **ML models:** scikit-learn (IsolationForest, LogisticRegression, LinearRegression)
- **Model serialization:** joblib
- **Storage format:** Parquet (intermediate), CSV (final output)
- **Alerting:** Airflow email operator (`send_email`)
