
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
]

TARGET = "target_kwh"


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted))
    }


def create_models():
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    # Add XGBoost only if installed.
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )

        print("XGBoost is available.")

    except ImportError:
        print("XGBoost not installed. Skipping it.")

    return models


def train_and_evaluate(df, dataset_name, model_folder):
    print(f"\n========== {dataset_name.upper()} ==========")

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Testing rows:", len(test))

    if train.empty or validation.empty or test.empty:
        raise ValueError("One of the chronological splits is empty.")

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    # 1. Evaluate persistence baseline.
    validation_results = []

    baseline_predictions = validation["lag_1"]

    baseline_metrics = calculate_metrics(
        y_val, baseline_predictions
    )

    validation_results.append({
        "model": "Persistence Baseline",
        **baseline_metrics
    })

    print("\nPersistence Baseline MAE:",
          round(baseline_metrics["MAE"], 4))

    # 2. Train candidate ML models.
    models = create_models()
    fitted_models = {}

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        metrics = calculate_metrics(y_val, predictions)

        validation_results.append({
            "model": model_name,
            **metrics
        })

        fitted_models[model_name] = model

        print(
            f"{model_name} | "
            f"Validation MAE: {metrics['MAE']:.4f} | "
            f"Validation RMSE: {metrics['RMSE']:.4f}"
        )

    # 3. Select the model with the lowest validation MAE.
    validation_df = pd.DataFrame(validation_results)

    validation_df = validation_df.sort_values(
        "MAE"
    ).reset_index(drop=True)

    best_model_name = validation_df.iloc[0]["model"]

    print("\nSelected model:", best_model_name)

    # 4. Refit selected ML model using train + validation.
    # The test set remains untouched until final evaluation.
    if best_model_name == "Persistence Baseline":
        final_model = None
        test_predictions = test["lag_1"].to_numpy()

    else:
        final_model = create_models()[best_model_name]

        combined = pd.concat(
            [train, validation],
            ignore_index=True
        )

        final_model.fit(
            combined[FEATURES],
            combined[TARGET]
        )

        test_predictions = final_model.predict(X_test)

    # 5. Final test evaluation.
    test_metrics = calculate_metrics(
        y_test, test_predictions
    )

    print("\n--- FINAL TEST RESULTS ---")
    print("Selected model:", best_model_name)
    print("Test MAE:", round(test_metrics["MAE"], 4))
    print("Test RMSE:", round(test_metrics["RMSE"], 4))

    # 6. Save validation comparison.
    validation_df["dataset"] = dataset_name

    validation_path = (
        REPORT_DIR / f"{model_folder}_validation_comparison.csv"
    )

    validation_df.to_csv(validation_path, index=False)

    # 7. Save final model artifact.
    artifact = {
        "model": final_model,
        "model_name": best_model_name,
        "features": FEATURES,
        "target": TARGET,
        "forecast_type": dataset_name,
        "frequency": "hourly"
    }

    joblib.dump(
        artifact,
        MODEL_DIR / f"{model_folder}_best_model.joblib"
    )

    # 8. Save test predictions for later analysis.
    prediction_df = pd.DataFrame({
        "timestamp": test["timestamp"].to_numpy(),
        "actual_kwh": y_test.to_numpy(),
        "predicted_kwh": test_predictions
    })

    if "building" in test.columns:
        prediction_df["building"] = test["building"].to_numpy()

    prediction_df.to_csv(
        REPORT_DIR / f"{model_folder}_test_predictions.csv",
        index=False
    )

    return {
        "dataset": dataset_name,
        "selected_model": best_model_name,
        "test_MAE": test_metrics["MAE"],
        "test_RMSE": test_metrics["RMSE"]
    }


def main():
    print("\n========== GRIDWISE FORECASTING TRAINING ==========")

    results = []

    # Individual forecasting: separate model selection for each building.
    individual_file = DATA_DIR / "individual_forecasting_features.csv"

    individual_df = pd.read_csv(individual_file)

    for building in sorted(individual_df["building"].unique()):

        building_df = individual_df[
            individual_df["building"] == building
        ].copy()

        safe_name = building.replace("Rat_education_", "").lower()

        result = train_and_evaluate(
            building_df,
            dataset_name=building,
            model_folder=f"individual_{safe_name}"
        )

        results.append(result)

    # Total campus forecasting.
    total_file = DATA_DIR / "total_forecasting_features.csv"

    total_df = pd.read_csv(total_file)

    result = train_and_evaluate(
        total_df,
        dataset_name="Total Campus",
        model_folder="total_campus"
    )

    results.append(result)

    # Final summary.
    summary_df = pd.DataFrame(results)

    summary_path = REPORT_DIR / "forecasting_test_summary.csv"

    summary_df.to_csv(summary_path, index=False)

    print("\n========== FINAL MODEL SUMMARY ==========")
    print(summary_df.to_string(index=False))

    print("\nSummary saved to:", summary_path)
    print("\nForecasting model training completed.")


if __name__ == "__main__":
    main()
