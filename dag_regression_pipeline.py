from airflow import DAG
from airflow.decorators import task
from airflow.utils.email import send_email
from datetime import datetime
import os

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import numpy as np
import joblib


# Paths inside the shared /data volume mounted to the Airflow container
DATA_PATH   = "/data/sales_data.csv"
MODEL_PATH  = "/data/regression_model.pkl"
OUTPUT_PATH = "/data/output/output_regression_prediction.csv"
CLEAN_PATH  = "/data/clean_data.parquet"


# Daily pipeline: reads sales data → trains a linear regression model → scores all records → exports results
with DAG(
    dag_id="regression_pipeline",
    start_date=datetime(2025, 5, 1),
    schedule="@daily",
    catchup=False,
    tags=["ml", "regression"],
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

        # Feature: advertising spend (USD)
        # Target:  sales (USD)
        X = df[['advertising_spend']]
        y = df['sales']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)
        # Persist model to disk so evaluate and predict tasks can reload it
        joblib.dump(model, MODEL_PATH)

        # Pass only test indices via XCom to avoid hitting XCom size limits on large datasets
        return {
            "test_index": X_test.index.tolist(),  # e.g. [4, 7, 15, 23, ...]
            "data_path": path                     # "/data/clean_data.parquet"
        }

    @task()
    def evaluate_model(model_input: dict) -> str:
        df = pd.read_parquet(model_input["data_path"])
        test_idx = model_input["test_index"]

        # Reconstruct the held-out test set using the indices from train_model
        X_test = df.loc[test_idx, ['advertising_spend']]
        y_test = df.loc[test_idx, 'sales']

        model = joblib.load(MODEL_PATH)
        predictions = model.predict(X_test)

        mae  = mean_absolute_error(y_test, predictions)
        mse  = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

        print(f"MAE:  {mae:.4f}")
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")
        print(f"MAPE: {mape:.4f}%")

        # [Previous behavior] Quality gate: fail the DAG run and stop all downstream tasks
        # if r2 < 0.80:
        #     send_email(...)
        #     raise ValueError(f"R² {r2:.4f} below threshold of 0.80!")

        # [Current behavior] Send alert email but allow downstream tasks to continue
        if r2 < 0.80:
            send_email(
                to="aungzawhtet.ec@gmail.com",
                subject="[Airflow Alert] Regression Model Quality Gate Warning",
                html_content=f"""
                    <h3>Regression Pipeline — Quality Gate Warning</h3>
                    <p>The model R² dropped below the required threshold. The pipeline will continue but results should be reviewed.</p>
                    <ul>
                        <li><b>MAE:</b>       {mae:.4f}</li>
                        <li><b>MSE:</b>       {mse:.4f}</li>
                        <li><b>RMSE:</b>      {rmse:.4f}</li>
                        <li><b>R²:</b>        {r2:.4f}</li>
                        <li><b>MAPE:</b>      {mape:.4f}%</li>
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

        X = df[['advertising_spend']]
        # Score the full dataset (not just the test set) for operational use
        df['predicted_sales'] = model.predict(X)  # continuous sales estimate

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