import sys
import os

# Ensure project root is on the path when running this file directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.model_selection import cross_validate, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from Preprocessing import run_preprocessing


def train_models(X_train, X_test, y_train, y_test):
    """
    Trains Linear Regression, Decision Tree, and Random Forest on
    the already-preprocessed data and evaluates each model with
    both train-test split and 5-fold cross-validation.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame  — preprocessed feature sets
    y_train, y_test : pd.Series     — target (LifeExpectancy)

    Returns
    -------
    results          : dict  — evaluation metrics per model
    trained_models   : dict  — fitted model objects
    """
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree":     DecisionTreeRegressor(max_depth=15,random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=300,max_depth=10,random_state=42, n_jobs=-1),
    }

    results = {}
    trained_models = {}

    # Combine for cross-validation
    X_all = pd.concat([X_train, X_test], ignore_index=True)
    y_all = pd.concat([y_train, y_test], ignore_index=True)

    for name, model in models.items():
        print(f"\n{'=' * 42}")
        print(f"  Evaluating: {name}")
        print(f"{'=' * 42}")

        # --- Train-Test Split evaluation ---
        print("Running Train-Test Split evaluation...")
        model.fit(X_train, y_train)
        trained_models[name] = model

        preds = model.predict(X_test)
        tts_r2   = r2_score(y_test, preds)
        tts_mae  = mean_absolute_error(y_test, preds)
        tts_rmse = mean_squared_error(y_test, preds) ** 0.5

        print(f"  Test R²:   {tts_r2:.4f}")
        print(f"  Test MAE:  {tts_mae:.2f}")
        print(f"  Test RMSE: {tts_rmse:.2f}")

        # --- 5-Fold Cross-Validation ---
        print("\nRunning 5-Fold Cross-Validation...")
        cv_scores = cross_validate(
            model, X_all, y_all, cv=kf,
            scoring={
                "r2":   "r2",
                "mae":  "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
            },
            n_jobs=-1,
        )

        cv_r2   = cv_scores["test_r2"]
        cv_mae  = -cv_scores["test_mae"]
        cv_rmse = -cv_scores["test_rmse"]

        print(f"  CV R² scores:  {cv_r2.round(4)}")
        print(f"  Mean CV R²:    {cv_r2.mean():.4f}")
        print(f"  Mean CV MAE:   {cv_mae.mean():.2f}")
        print(f"  Mean CV RMSE:  {cv_rmse.mean():.2f}")

        results[name] = {
            "TTS R2":       tts_r2,
            "TTS MAE":      tts_mae,
            "TTS RMSE":     tts_rmse,
            "CV Mean R2":   cv_r2.mean(),
            "CV Mean MAE":  cv_mae.mean(),
            "CV Mean RMSE": cv_rmse.mean(),
        }

    return results, trained_models


def print_summary(results):
    """Prints a formatted comparison table of all model results."""
    print("\n\n" + "=" * 60)
    print("              FINAL MODEL COMPARISON")
    print("=" * 60)
    for name, m in results.items():
        print(f"\n{name}:")
        print(f"  [Train-Test Split]  R²: {m['TTS R2']:.4f} | MAE: {m['TTS MAE']:.2f} | RMSE: {m['TTS RMSE']:.2f}")
        print(f"  [5-Fold CV]         R²: {m['CV Mean R2']:.4f} | MAE: {m['CV Mean MAE']:.2f} | RMSE: {m['CV Mean RMSE']:.2f}")


def main():
    # 1. Load, clean, split, and preprocess data — all in one call
    X_train, X_test, y_train, y_test = run_preprocessing()

    # 2. Train and evaluate all models
    results, trained_models = train_models(X_train, X_test, y_train, y_test)

    # 3. Print summary
    print_summary(results)

    return results, trained_models

    try:
        from TrainModel.save_model import take_best_model_and_save
    except ImportError:
        from save_model import take_best_model_and_save

    take_best_model_and_save(results, trained_models)

    return results, trained_models

def results_final():
    results, trained_pipelines = main()
    return results, trained_pipelines

if __name__ == "__main__":
    main()