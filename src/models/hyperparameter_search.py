import sys
import argparse
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer  # Kluczowe do naprawy błędów NaN

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

try:
    from src.models.model_zoo import get_model
except ImportError:
    print("[ERROR] Nie znaleziono src.models.model_zoo. Upewnij się, że uruchamiasz z venv.")
    sys.exit(1)


NAME_MAPPING = {
    "LogisticRegression": "logistic",
    "RandomForest": "rf",
    "SVM": "svm",
    "XGBoost": "xgb",
    "LightGBM": "lgbm",
    "MLP_scikit-learn": "mlp"
}

PARAM_GRIDS = {
    "LogisticRegression": {
        "clf__C": [0.1, 1, 10],
        "clf__solver": ["lbfgs"],
        "clf__class_weight": ["balanced", None]
    },
    "RandomForest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [10, 20, None],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf": [2, 4],
        "clf__class_weight": ["balanced"]
    },
    "SVM": {

        "clf__C": [1, 10, 50],
        "clf__kernel": ["rbf"],
        "clf__gamma": ["scale", 0.1],
        "clf__probability": [True],
        "clf__class_weight": ["balanced"]
    },
    "XGBoost": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 6],
        "clf__learning_rate": [0.05, 0.1],
        "clf__scale_pos_weight": [1, 5]
    },
    "LightGBM": {
        "clf__n_estimators": [100, 200],
        "clf__num_leaves": [31, 50],
        "clf__learning_rate": [0.05, 0.1],
        "clf__class_weight": ["balanced"]
    },
    "MLP_scikit-learn": {
        "clf__hidden_layer_sizes": [(50,), (100,), (100, 50)],
        "clf__activation": ["relu"],
        "clf__alpha": [0.0001, 0.001],
        "clf__max_iter": [500]
    }
}

def plot_search_results(grid, model_name, out_dir):
    try:
        results_df = pd.DataFrame(grid.cv_results_)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        params = [col for col in results_df.columns if col.startswith("param_") and results_df[col].nunique() > 1]

        for param in params:
            plt.figure(figsize=(8, 5))
            sns.boxplot(x=param, y="mean_test_score", data=results_df)

            clean_name = param.replace("param_clf__", "")
            plt.title(f"{model_name}: {clean_name}")
            plt.ylabel("ROC-AUC")
            plt.xlabel(clean_name)
            plt.xticks(rotation=45)
            plt.tight_layout()

            filename = out_dir / f"{model_name}_{clean_name}.png"
            plt.savefig(filename)
            plt.close()
    except Exception:
        pass

def run_hyperparameter_search(data_path, out_dir, search_method="grid", n_iter=20, model=None):
    print(f"[INFO] Wczytywanie danych: {data_path}")
    df = pd.read_csv(data_path)

    if 'defective' not in df.columns:
        raise ValueError("Brak kolumny 'defective' w danych.")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    X = df.drop(columns=['defective'])
    y = df['defective'].astype(int)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = Path(data_path).stem
    config_path = BASE_DIR / "configs" / f"best_params_{dataset_name}.json"

    current_params = {}
    if config_path.exists():
        try:
            with open(config_path, "r") as f:
                current_params = json.load(f)
            if "NASA_models" in current_params:
                del current_params["NASA_models"]
        except Exception:
            current_params = {}

    for display_name, grid in PARAM_GRIDS.items():
        print(f"\n" + "-"*60)
        print(f" TUNING: {display_name}")
        print("-"*60)

        zoo_name = NAME_MAPPING.get(display_name)
        if not zoo_name:
            continue

        try:
            model = get_model(zoo_name, {})

            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", model)
            ])

            # 3 foldy
            search = GridSearchCV(
                pipe,
                grid,
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )

            search.fit(X, y)

            print(f"  ROC-AUC = {search.best_score_:.4f}")
            print(f"  Parametry: {search.best_params_}")

            plot_search_results(search, display_name, out_dir)

            clean_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            current_params[display_name] = clean_params

            with open(config_path, "w") as f:
                json.dump(current_params, f, indent=4)

        except Exception as e:
            print(f"[ERROR] Nie udało się policzyć {display_name}: {e}")
            continue

    print(f"\n[SUCCESS] Zakończono strojenie.")
    print(f"[INFO] Wyniki w: {config_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_hyperparameter_search(args.data, args.out)