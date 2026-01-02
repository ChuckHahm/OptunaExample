"""
Optuna Basic Example

This example demonstrates how to use Optuna for hyperparameter optimization.
It optimizes a machine learning model (SVR or RandomForest) on a regression dataset.
"""

import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
    plot_contour,
)
import sklearn
import numpy as np
import os


# Load dataset once before optimization (not inside the objective function)
def load_dataset():
    """
    Load the dataset. Tries California Housing first, falls back to synthetic data if download fails.
    """
    try:
        X, y = sklearn.datasets.fetch_california_housing(return_X_y=True)
        print("Using California Housing dataset")
        return X, y
    except Exception as e:
        print(f"Could not download California Housing dataset: {e}")
        print("Using synthetic regression dataset instead")
        # Generate a synthetic regression dataset
        X, y = sklearn.datasets.make_regression(
            n_samples=1000, 
            n_features=8, 
            n_informative=5,
            noise=10.0,
            random_state=42
        )
        return X, y


# Define an objective function to be minimized.
def objective(trial, X, y):
    """
    Objective function that Optuna will optimize.
    
    Args:
        trial: A Trial object that suggests hyperparameters.
        X: Feature matrix
        y: Target vector
    
    Returns:
        Mean squared error (to be minimized).
    """
    # Invoke suggest methods of a Trial object to generate hyperparameters.
    regressor_name = trial.suggest_categorical("regressor", ["SVR", "RandomForest"])
    
    if regressor_name == "SVR":
        svr_c = trial.suggest_float("svr_c", 1e-10, 1e10, log=True)
        regressor_obj = sklearn.svm.SVR(C=svr_c)
    else:
        rf_max_depth = trial.suggest_int("rf_max_depth", 2, 32)
        regressor_obj = sklearn.ensemble.RandomForestRegressor(max_depth=rf_max_depth)

    # Split the dataset
    X_train, X_val, y_train, y_val = sklearn.model_selection.train_test_split(
        X, y, random_state=0
    )

    # Train and evaluate the model
    regressor_obj.fit(X_train, y_train)
    y_pred = regressor_obj.predict(X_val)

    # Calculate mean squared error (this is what we want to minimize)
    error = sklearn.metrics.mean_squared_error(y_val, y_pred)

    return error  # An objective value linked with the Trial object.


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Optuna optimization example")
    parser.add_argument(
        "--storage",
        type=str,
        default="sqlite:///optuna_study.db",
        help="Storage URL for Optuna study (default: sqlite:///optuna_study.db)"
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default="optuna_example",
        help="Name of the study (default: optuna_example)"
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Don't save to database (dashboard won't be available)"
    )
    args = parser.parse_args()
    
    print("Starting Optuna optimization...")
    print("=" * 50)
    
    # Load dataset once
    X, y = load_dataset()
    
    # Create a new study (optimization session)
    # Use database storage if not disabled (enables dashboard access)
    if args.no_dashboard:
        study = optuna.create_study(direction="minimize")
        print("Running without database storage (dashboard disabled)")
    else:
        study = optuna.create_study(
            direction="minimize",
            study_name=args.study_name,
            storage=args.storage,
            load_if_exists=True  # Load existing study if it exists
        )
        print(f"Study saved to: {args.storage}")
        print(f"Study name: {args.study_name}")
        print("Dashboard available! Run: optuna-dashboard {storage}".format(storage=args.storage))
    
    # Invoke optimization of the objective function
    # Pass X and y to the objective function
    study.optimize(
        lambda trial: objective(trial, X, y), 
        n_trials=100, 
        show_progress_bar=True
    )
    
    # Display results
    print("\n" + "=" * 50)
    print("Optimization finished!")
    print(f"Number of finished trials: {len(study.trials)}")
    print(f"Best trial:")
    print(f"  Value (MSE): {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")
    print("=" * 50)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    os.makedirs("visualizations", exist_ok=True)
    
    try:
        # 1. Optimization History - shows how the objective value improved over trials
        print("  - Creating optimization history plot...")
        fig_history = plot_optimization_history(study)
        fig_history.write_html("visualizations/optimization_history.html")
        print("    Saved: visualizations/optimization_history.html")
        
        # 2. Parameter Importance - shows which hyperparameters matter most
        print("  - Creating parameter importance plot...")
        try:
            fig_importance = plot_param_importances(study)
            fig_importance.write_html("visualizations/param_importance.html")
            print("    Saved: visualizations/param_importance.html")
        except Exception as e:
            print(f"    Skipped parameter importance (need more trials): {e}")
        
        # 3. Parallel Coordinate Plot - shows relationships between parameters and objective
        print("  - Creating parallel coordinate plot...")
        try:
            fig_parallel = plot_parallel_coordinate(study)
            fig_parallel.write_html("visualizations/parallel_coordinate.html")
            print("    Saved: visualizations/parallel_coordinate.html")
        except Exception as e:
            print(f"    Skipped parallel coordinate plot: {e}")
        
        # 4. Contour Plot - shows 2D parameter relationships (only for continuous params)
        print("  - Creating contour plot...")
        try:
            # Only create contour if we have continuous parameters
            if any("svr_c" in str(trial.params) for trial in study.trials):
                fig_contour = plot_contour(study, params=["svr_c", "regressor"])
                fig_contour.write_html("visualizations/contour.html")
                print("    Saved: visualizations/contour.html")
            else:
                print("    Skipped contour plot (no suitable continuous parameters)")
        except Exception as e:
            print(f"    Skipped contour plot: {e}")
        
        print("\n" + "=" * 50)
        print("Visualizations saved to 'visualizations/' directory")
        print("Open the HTML files in a web browser to view the interactive plots.")
        print("=" * 50)
        
    except ImportError as e:
        print(f"\nWarning: Could not create visualizations. Install plotly: pip install plotly kaleido")
        print(f"Error: {e}")
    
    # Dashboard information
    if not args.no_dashboard:
        print("\n" + "=" * 50)
        print("OPTUNA DASHBOARD")
        print("=" * 50)
        print(f"To view the dashboard, run:")
        print(f"  optuna-dashboard {args.storage}")
        print(f"\nThen open http://localhost:8080 in your web browser")
        print("=" * 50)
