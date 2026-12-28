from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))


def select_model() -> str:
    from ML_Model.api.model_selection import select_best_model

    return select_best_model()


def train_selected_model(model_name: str) -> None:
    from ML_Model.api.train_model import main

    main(model_name=model_name)


with DAG(
    dag_id="house_price_train_and_select",
    description="Compare candidate models, then refit the cross-validation winner.",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["house-prices", "mlflow"],
) as dag:
    model_selection = PythonOperator(
        task_id="model_selection",
        python_callable=select_model,
    )
    train_model = PythonOperator(
        task_id="train_selected_model",
        python_callable=train_selected_model,
        op_kwargs={"model_name": "{{ ti.xcom_pull(task_ids='model_selection') }}"},
    )

    model_selection >> train_model
