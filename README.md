# House Price Prediction AI/ML Project

This project involves building a machine learning model to predict house prices based on various features. The goal is to develop a model that accurately predicts house prices given a set of input features.

- Dataset: [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- Cross-validation scores are logged as MLflow runs. Earlier saved scores were produced with preprocessing performed before cross-validation and should not be treated as leakage-free estimates.

## File Structure

```text
house-price-prediction/
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- mlflow.db                         # Local MLflow SQLite store
|-- ML_Model/
|   |-- api/
|   |   |-- main.py                   # FastAPI prediction service
|   |   |-- model_selection.py        # Cross-validation and candidate selection
|   |   |-- train_model.py            # Fit and save the deployment pipeline
|   |   `-- artifacts/                # Generated model and prediction CSV outputs
|   |-- data_set/
|   |   |-- data_description.txt
|   |   |-- test.csv
|   |   `-- train.csv
|   |-- api/
|   |   |-- artifacts/                 # Generated model and evaluation outputs
|   |   |-- main.py                    # FastAPI prediction service
|   |   `-- train_model.py             # Fit and save the deployment pipeline
|   `-- src/
|       |-- main.ipynb                 # Analysis, model comparison, MLflow logging
|       `-- mlruns/                    # Older filesystem-store runs
|-- mlflow.db                           # Current SQLite MLflow tracking store
|-- requirements.txt
`-- README.md
```

The current notebook and API log MLflow run metadata to `mlflow.db`. The
existing experiment's artifact URI is under `ML_Model/src/mlruns/1`, so logged
fold metrics and manifests are written there.

## Libraries Used
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- MLflow

## Data Loading and Analysis
- The training and test datasets are loaded from CSV files.
- Exploratory data analysis is performed to understand the structure and characteristics of the data.
- Data visualization techniques such as histograms, box plots, and heatmaps are used to analyze the distribution of features and identify missing values.

## Data Preprocessing
- Missing values are handled using appropriate techniques such as imputation or dropping columns.
- Categorical variables are encoded using one-hot encoding.
- Numerical features are standardized to ensure uniformity and improve model performance.

## Model Selection and Training
- Several regression models are considered, including Linear Regression, SVR, SGDRegressor, KNeighborsRegressor, DecisionTreeRegressor, RandomForestRegressor, GradientBoostingRegressor, XGBRegressor, and MLPRegressor.
- Cross-validation is used to evaluate each model's performance based on the R-squared score.
- The GradientBoostingRegressor model is selected based on its superior performance.

## Model Evaluation

- Cross-validation evaluation run metadata for candidate models is stored in the repository-root `mlflow.db` SQLite database under the `house-price-model-comparison` experiment. Logged artifacts use that experiment's artifact URI. Start the MLflow UI from the repository root with `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` to compare runs and metrics.
- GradientBoostingRegressor is selected as the best model from the notebook's cross-validation comparison. `ML_Model/api/train_model.py` refits its full preprocessing-and-model pipeline on the labeled training data and saves it to `ML_Model/api/artifacts/gradient_boosting_pipeline.joblib`.
- The per-model evaluation runs and the full-data deployment-refit run are tracked separately in MLflow. The latter is the model artifact used by the API.

### MLflow Tracking

The model-comparison section in `ML_Model/src/main.ipynb` evaluates each candidate with 7-fold shuffled cross-validation (seed 45), fitting imputation, scaling, and one-hot encoding within each fold to avoid validation leakage. Each candidate is logged as a separate run in the `house-price-model-comparison` experiment.

Runs are stored in the repository-root `mlflow.db` SQLite database, not in `mlruns/`. From the repository root, start the UI with `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open `http://127.0.0.1:5000` and select the experiment. Runs include fold-level and aggregate R², RMSE, and MAE, model/CV parameters, dataset checksum, package versions, fold scores, and a preprocessing manifest. No remote tracking server or credentials are required.

## FastAPI Inference

The best model, GradientBoostingRegressor, is served with FastAPI using the saved preprocessing-and-model pipeline. From the repository root, train and save the deployment pipeline, then start the API:

```powershell
.\.venv\Scripts\python.exe ML_Model\api\train_model.py
.\.venv\Scripts\python.exe -m uvicorn ML_Model.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to send a request to `POST /predict`. Provide the 79 raw feature values under `features`; `Id` is optional and ignored. The API returns the predicted `sale_price`. `GET /health` reports whether the model is loaded.

## Airflow Orchestration

`dags/house_price_training.py` defines the manually triggered
`house_price_train_and_select` DAG. The `model_selection` task evaluates the ten
candidate regressors with the same seven-fold, fold-local preprocessing and
MLflow tracking used by the notebook. `train_selected_model` waits for that
task, receives its winning estimator through XCom, refits it on all labeled
rows, and saves the deployment pipeline and MLflow run.

Apache Airflow is intended to run on Linux, WSL, or Docker rather than native
Windows. Install Airflow using its official instructions and the project
packages from `requirements.txt` in the Airflow environment, and ensure the
Airflow scheduler and workers can access this repository. Then set the DAG
folder to this repo's `dags/` directory and start Airflow:

Use the same scikit-learn version in the Airflow training environment and the
environment that loads the saved model; scikit-learn model files are not
guaranteed to be compatible across versions.

```bash
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
airflow standalone
```

In the Airflow UI at `http://localhost:8080`, enable
`house_price_train_and_select` and click **Trigger DAG**. Confirm that both
`model_selection` and `train_selected_model` finish with a green success state.
The same DAG can be triggered from a terminal with:

```bash
airflow dags trigger house_price_train_and_select
```


## Acknowledgments
[Linkedin](https://www.linkedin.com/in/nirdesh-devadiya-55b408209)
