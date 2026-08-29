import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb


def train_and_save(dataset_path="data/dataset.csv", models_dir="models"):
    """Train 4 models, evaluate, save all + best model + metrics JSON"""
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {dataset_path} shape: {df.shape}")

    # Features & target
    X = df.drop(columns=["Calories_Burnt", "User_ID"], errors="ignore")
    y = df["Calories_Burnt"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    num_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_features = X.select_dtypes(include=["object", "string"]).columns.tolist()
    print("Numeric features:", num_features)
    print("Categorical features:", cat_features)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "XGBoost": xgb.XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1, verbosity=0)
    }

    results = {}
    best_model, best_model_name, best_rmse = None, None, float("inf")

    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {
            "MAE": float(round(mae, 4)),
            "RMSE": float(round(rmse, 4)),
            "R2": float(round(r2, 4))
        }

        joblib.dump(pipe, os.path.join(models_dir, f"{name.replace(' ', '')}.pkl"))

        if rmse < best_rmse:
            best_rmse, best_model, best_model_name = rmse, pipe, name

        print(f"{name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.4f}")

    # Save everything
    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    with open(os.path.join(models_dir, "model_performance.json"), "w") as f:
        json.dump({"best_model": best_model_name, "performance": results}, f, indent=4)

    print(f"\n✅ Best model: {best_model_name} (RMSE={best_rmse:.2f})")
    return {"best_model": best_model_name, "performance": results}


if __name__ == "__main__":
    train_and_save()
