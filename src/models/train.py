import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===============================
# CONFIG
# ===============================
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Savings_Prediction_Production")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Ensure this matches your actual file name (v1 vs v2)
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_v3.csv"

TARGET_COLUMN = "Desired_Savings"
RANDOM_STATE = 42

# ===============================
# HELPER: METRICS
# ===============================
def eval_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred, squared=False),
        "r2": r2_score(y_true, y_pred),
    }

# ===============================
# TRAIN & REGISTER
# ===============================
def main():
    # 1. Load Data
    df = pd.read_csv(DATA_PATH)
    df = df.select_dtypes(include="number")
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # 2. Configure Model Parameters
    # Defining them in a dict first makes logging easier
    params = {
        "n_estimators": 200,
        "random_state": RANDOM_STATE,
        "max_depth": None
    }

    model = RandomForestRegressor(**params)

    # 3. Run MLflow
    with mlflow.start_run(run_name="RandomForest_v3"):
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        preds = model.predict(X_test)

        # Evaluate
        metrics = eval_metrics(y_test, preds)

        # --- LOGGING TO UI ---
        print(f"Logging params: {params}")
        mlflow.log_params(params)
        
        print(f"Logging metrics: {metrics}")
        mlflow.log_metrics(metrics)

        # --- REGISTRATION ---
        # This saves the model artifact and registers it
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name="IncomeInequalityModel"
        )

        print("✅ RandomForest trained, logged, and registered as 'IncomeInequalityModel'")

if __name__ == "__main__":
    main()