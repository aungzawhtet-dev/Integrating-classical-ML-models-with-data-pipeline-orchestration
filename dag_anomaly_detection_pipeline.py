from airflow import DAG
from airflow.decorators import task
from airflow.utils.email import send_email
from datetime import datetime
import os

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
import numpy as np
import joblib


# Paths inside the shared /data volume mounted to the Airflow container
DATA_PATH   = "/data/transaction_data.csv"
MODEL_PATH  = "/data/anomaly_model.pkl"
OUTPUT_PATH = "/data/output/output_anomaly_detection.csv"
CLEAN_PATH  = "/data/clean_data_anomaly.parquet"


# Daily pipeline: reads transaction data → trains Isolation Forest → flags anomalies → exports results
with DAG(
    dag_id="anomaly_detection_pipeline",
    start_date=datetime(2025, 5, 1),
    schedule="@daily",
    catchup=False,
    tags=["ml", "anomaly_detection"],
) as dag:

    @task()
    def extract_data() -> str:
        # Convert CSV to Parquet early — faster reads for downstream tasks
        df = pd.read_csv(DATA_PATH)
        os.makedirs("/data", exist_ok=True)
        df.to_parquet(CLEAN_PATH, index=False)
        return CLEAN_PATH  # pass path via XCom, not the DataFrame itself

    @task()
    def transform_data(path: str) -> str:
        df = pd.read_parquet(path)
        # Drop rows with any missing values; model features must be complete
        df = df.dropna()
        df.to_parquet(CLEAN_PATH, index=False)
        return CLEAN_PATH

    @task()
    def train_model(path: str) -> dict:
        df = pd.read_parquet(path)

        # Features: transaction amount (USD) and how often the customer transacts per month
        X = df[['transaction_amount', 'transaction_frequency']]

        # IsolationForest is unsupervised — no y labels needed
        # We still split so evaluate_model runs on held-out data the model has never seen
        X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

        model = IsolationForest(contamination=0.05, random_state=42)
        model.fit(X_train)
        # Persist model to disk so evaluate and predict tasks can reload it
        joblib.dump(model, MODEL_PATH)

        # Pass only test indices via XCom to avoid hitting XCom size limits on large datasets
        return {
            "test_index": X_test.index.tolist(),  # e.g. [4, 7, 15, 23, ...]
            "data_path": path                     # "/data/clean_data_anomaly.parquet"
        }

    @task()
    def evaluate_model(model_input: dict) -> str:
        df = pd.read_parquet(model_input["data_path"])
        test_idx = model_input["test_index"]

        # Reconstruct the held-out test set using the indices from train_model
        X_test = df.loc[test_idx, ['transaction_amount', 'transaction_frequency']]

        model = joblib.load(MODEL_PATH)
        predictions = model.predict(X_test)            # 1 = normal, -1 = anomaly
        scores      = model.decision_function(X_test)  # higher = more normal, lower = more anomalous

        # Convert IsolationForest labels to intuitive flags: -1 → 1 (anomaly), 1 → 0 (normal)
        anomaly_flags = (predictions == -1).astype(int)

        total        = len(X_test)
        n_anomalies  = int(anomaly_flags.sum())
        anomaly_rate = (n_anomalies / total) * 100
        mean_score_normal  = float(scores[anomaly_flags == 0].mean()) if (anomaly_flags == 0).any() else float('nan')
        mean_score_anomaly = float(scores[anomaly_flags == 1].mean()) if (anomaly_flags == 1).any() else float('nan')

        print(f"Total Records (Test):  {total}")
        print(f"Anomalies Detected:    {n_anomalies}")
        print(f"Anomaly Rate:          {anomaly_rate:.2f}%")
        print(f"Mean Score (Normal):   {mean_score_normal:.4f}")
        print(f"Mean Score (Anomaly):  {mean_score_anomaly:.4f}")

        # [Previous behavior] Quality gate: fail the DAG run and stop all downstream tasks
        # if anomaly_rate > 10.0:
        #     send_email(...)
        #     raise ValueError(f"Anomaly rate {anomaly_rate:.2f}% exceeded threshold of 10%!")

        # [Current behavior] Send alert email but allow downstream tasks to continue
        if anomaly_rate > 10.0:
            send_email(
                to="aungzawhtet.ec@gmail.com",
                subject="[Airflow Alert] Anomaly Detection — High Anomaly Rate Warning",
                html_content=f"""
                    <h3>Anomaly Detection Pipeline — Quality Gate Warning</h3>
                    <p>The anomaly rate exceeded the expected threshold. This may indicate data quality issues or a misconfigured contamination parameter. The pipeline will continue but results should be reviewed.</p>
                    <ul>
                        <li><b>Total Records (Test):</b>  {total}</li>
                        <li><b>Anomalies Detected:</b>    {n_anomalies}</li>
                        <li><b>Anomaly Rate:</b>          {anomaly_rate:.2f}%</li>
                        <li><b>Mean Score (Normal):</b>   {mean_score_normal:.4f}</li>
                        <li><b>Mean Score (Anomaly):</b>  {mean_score_anomaly:.4f}</li>
                        <li><b>Threshold:</b>             10.00%</li>
                    </ul>
                    <p>Please review the input data or adjust the contamination parameter.</p>
                """,
            )

        return model_input["data_path"]  # pass path forward to generate_predictions

    @task()
    def generate_predictions(path: str) -> str:
        df = pd.read_parquet(path)
        model = joblib.load(MODEL_PATH)

        X = df[['transaction_amount', 'transaction_frequency']]
        # Score the full dataset (not just the test set) for operational use
        df['anomaly_flag']  = (model.predict(X) == -1).astype(int)  # 1 = anomaly, 0 = normal
        df['anomaly_score'] = model.decision_function(X)             # lower = more anomalous

        df.to_parquet(path, index=False)
        return path

    @task()
    def load_results(path: str):
        os.makedirs("/data/output", exist_ok=True)  # airflow creates this = airflow owns it
        df = pd.read_parquet(path)
        df.to_csv(OUTPUT_PATH, index=False)
        print(f"Pipeline completed! {len(df)} rows saved to {OUTPUT_PATH}")

    # Task dependency chain: each task receives the output path of the previous step
    raw       = extract_data()
    cleaned   = transform_data(raw)
    trained   = train_model(cleaned)
    evaluated = evaluate_model(trained)
    predicted = generate_predictions(evaluated)
    load_results(predicted)
