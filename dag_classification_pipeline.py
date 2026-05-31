from airflow import DAG
from airflow.decorators import task
from airflow.utils.email import send_email
from datetime import datetime
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import joblib


# Paths inside the shared /data volume mounted to the Airflow container
DATA_PATH = "/data/customer_data.csv"
MODEL_PATH = "/data/classification_model.pkl"
OUTPUT_PATH = "/data/output/output_classification_prediction.csv"
CLEAN_PATH = "/data/clean_data.parquet"


# Daily pipeline: reads customer data → trains a churn classifier → scores all customers → exports results
with DAG(
    dag_id="classification_pipeline",
    start_date=datetime(2025, 5, 1),
    schedule="@daily",
    catchup=False,
    tags=["ml", "classification"],
) as dag:

    @task()
    def extract_data() -> str:
        # Convert CSV to Parquet early — faster reads for downstream tasks
        df = pd.read_csv(DATA_PATH)
        os.makedirs("/data", exist_ok=True)
        df.to_parquet(CLEAN_PATH, index=False)
        return CLEAN_PATH  # pass path via XCom, not the DataFrame itself
    
    # raw     = extract_data()       # returns "/data/clean_data.parquet"
    # cleaned = transform_data(raw)  # raw is passed in as `path`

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

        # Features: customer tenure (months) and monthly spend (amount)
        # Target: churn (binary 0/1)
        X = df[['tenure', 'monthly_spend']]
        y = df['churn']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LogisticRegression()
        model.fit(X_train, y_train)
        # Persist model to disk so evaluate and predict tasks can reload it
        joblib.dump(model, MODEL_PATH)

        # Pass only test indices via XCom to avoid hitting XCom size limits on large datasets
        return {
            "test_index": X_test.index.tolist(), # e.g. [4, 7, 15, 23, ...]
            "data_path": path                    # "/data/clean_data.parquet"
        }

    @task()
    def evaluate_model(model_input: dict) -> str:
        df = pd.read_parquet(model_input["data_path"])
        test_idx = model_input["test_index"]

        # Reconstruct the held-out test set using the indices from train_model
        X_test = df.loc[test_idx, ['tenure', 'monthly_spend']]
        y_test = df.loc[test_idx, 'churn']

        model = joblib.load(MODEL_PATH)
        predictions = model.predict(X_test)

        accuracy  = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall    = recall_score(y_test, predictions)
        f1        = f1_score(y_test, predictions)

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        # [Previous behavior] Quality gate: fail the DAG run and stop all downstream tasks
        # if accuracy < 0.80:
        #     send_email(...)
        #     raise ValueError(f"Accuracy {accuracy:.4f} below threshold of 0.80!")

        # [Current behavior] Send alert email but allow downstream tasks to continue
        if accuracy < 0.80:
            send_email(
                to="aungzawhtet.ec@gmail.com",
                subject="[Airflow Alert] Churn Model Quality Gate Warning",
                html_content=f"""
                    <h3>Classification Pipeline — Quality Gate Warning</h3>
                    <p>The model accuracy dropped below the required threshold. The pipeline will continue but results should be reviewed.</p>
                    <ul>
                        <li><b>Accuracy:</b>  {accuracy:.4f}</li>
                        <li><b>Precision:</b> {precision:.4f}</li>
                        <li><b>Recall:</b>    {recall:.4f}</li>
                        <li><b>F1 Score:</b>  {f1:.4f}</li>
                        <li><b>Threshold:</b> 0.80</li>
                    </ul>
                    <p>Please review the training data or model parameters.</p>
                """,
            )

        return model_input["data_path"]  # pass path forward to generate_predictions

    @task()
    def generate_predictions(path: str) -> str:
        df = pd.read_parquet(path)
        model = joblib.load(MODEL_PATH)

        X = df[['tenure', 'monthly_spend']]
        # Score the full dataset (not just the test set) for operational use
        df['churn_probability'] = model.predict_proba(X)[:, 1]  # probability of churn class
        df['churn_prediction']  = model.predict(X)              # binary churn label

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
