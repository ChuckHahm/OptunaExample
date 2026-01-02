# Optuna Experiment Project

This project demonstrates how to use Optuna for hyperparameter optimization.

## Installation

### Using Conda (Recommended)

Create and activate a conda environment:

```bash
conda env create -f environment.yml
conda activate optuna-experiment
```

### Using pip

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Running the Optimization

Run the example:

```bash
python Example/OptunaExample.py
```

By default, the study is saved to a SQLite database (`optuna_study.db`) which enables dashboard access. To run without database storage:

```bash
python Example/OptunaExample.py --no-dashboard
```

### Optuna Dashboard

The Optuna Dashboard provides a real-time web interface to monitor and analyze your optimization studies.

**Start the dashboard:**

```bash
# Using the provided script
./run_dashboard.sh

# Or directly with optuna-dashboard
optuna-dashboard sqlite:///optuna_study.db
```

Then open **http://localhost:8080** in your web browser.

**Dashboard Features:**
- Real-time monitoring of optimization progress
- Interactive visualizations (optimization history, parameter importance, etc.)
- Trial details and comparison
- Filter and search trials
- Export study data

**Note:** The dashboard can be run while optimization is in progress to monitor trials in real-time, or after optimization completes to analyze results.

## What is Optuna?

Optuna is an automatic hyperparameter optimization software framework, particularly designed for machine learning. It features an imperative, define-by-run style user API that allows users to construct the search space dynamically.

## Example Overview

The example in `Example/OptunaExample.py` demonstrates:

- Creating an Optuna study
- Defining an objective function that suggests hyperparameters
- Optimizing a machine learning model (SVR or RandomForest) on a regression dataset
- Finding the best hyperparameters through multiple trials
- **Generating interactive visualizations** of the optimization process

The example will run 100 trials and find the best hyperparameters for the chosen regressor.

### Visualizations

After optimization completes, the script automatically generates several interactive HTML visualizations in the `visualizations/` directory:

1. **Optimization History** (`optimization_history.html`) - Shows how the objective value improved over trials
2. **Parameter Importance** (`param_importance.html`) - Shows which hyperparameters have the most impact on performance
3. **Parallel Coordinate Plot** (`parallel_coordinate.html`) - Shows relationships between parameters and objective values
4. **Contour Plot** (`contour.html`) - Shows 2D relationships between continuous parameters

Open the HTML files in any web browser to view the interactive plots. These visualizations help you understand:
- How quickly the optimization converged
- Which hyperparameters are most important
- Relationships between different parameter combinations

### Command Line Options

The example script supports several command-line options:

```bash
python Example/OptunaExample.py --help
```

- `--storage STORAGE_URL`: Specify the storage URL (default: `sqlite:///optuna_study.db`)
- `--study-name NAME`: Name of the study (default: `optuna_example`)
- `--no-dashboard`: Don't save to database (disables dashboard access)

