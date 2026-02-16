"""
src/models/training.py
Główna pętla treningowa eksperymentów (NASA/AEEEM).
Obsługuje: wczytywanie, preprocessing, SMOTE, trening modeli, zapis artefaktów
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler as SkMinMaxScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

from src.utils.preprocessing import preprocess_features, get_imputers, get_feature_selectors
from src.utils.io import load_best_params, save_model
from src.eval.metrics import compute_all_metrics
from src.models.model_zoo import get_model

def get_default_clfs(best_params=None, quick=False):
    """Tworzy słownik klasyfikatorów z parametrami (domyślne lub z tuningu)."""
    best_params = best_params or {}

    def use_params(name, defaults):
        return best_params.get(name, defaults)

    if quick:
        return {
            "LogisticRegression": get_model("logistic", use_params("LogisticRegression", {"max_iter": 200})),
            "RandomForest": get_model("rf", use_params("RandomForest", {"n_estimators": 20})),
            "SVM": get_model("svm", use_params("SVM", {})),
            "XGBoost": get_model("xgb", use_params("XGBoost", {"n_estimators": 20})),
            "LightGBM": get_model("lgbm", use_params("LightGBM", {"n_estimators": 20})),
            "MLP_scikit-learn": get_model("mlp", use_params("MLP_scikit-learn", {"max_iter": 200})),
            "MLP_TENSORFLOW": get_model("mlp_tf", use_params("MLP_TENSORFLOW", {"epochs": 3, "hidden_layers": (64,)})),
            "MLP_PyTorch": get_model("mlp_pt", use_params("MLP_PyTorch", {"epochs": 3, "hidden_dim": 32}))
        }
    else:
        return {
            "LogisticRegression": get_model("logistic", use_params("LogisticRegression", {"max_iter": 1000})),
            "RandomForest": get_model("rf", use_params("RandomForest", {"n_estimators": 200})),
            "SVM": get_model("svm", use_params("SVM", {})),
            "XGBoost": get_model("xgb", use_params("XGBoost", {"n_estimators": 300})),
            "LightGBM": get_model("lgbm", use_params("LightGBM", {"n_estimators": 300})),
            "MLP_scikit-learn": get_model("mlp", use_params("MLP_scikit-learn", {"max_iter": 1000})),
            "MLP_TENSORFLOW": get_model("mlp_tf", use_params("MLP_TENSORFLOW", {"epochs": 20, "hidden_layers": (128, 64)})),
            "MLP_PyTorch": get_model("mlp_pt", use_params("MLP_PyTorch", {"epochs": 20, "hidden_dim": 64}))
        }


def run_experiment(
        data_path,
        out_dir,
        params_path,
        n_splits=5,
        random_state=42,
        models=None,
        quick=False,
        balance=False,
        xai_only=False
):
    print(f"--- Loading data: {data_path} ---")
    df = pd.read_csv(data_path)
    if 'defective' not in df.columns:
        raise ValueError("Target column 'defective' missing.")

    # wstępny preprocessing
    X_df = preprocess_features(df.drop(columns=['defective']).copy())
    y = df['defective'].astype(int).values
    original_feature_names = X_df.columns.tolist()
    X = X_df

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # konfiguracja modeli
    print(f"Loading params: {params_path} ---")
    best_params = load_best_params(params_path)
    clfs = get_default_clfs(best_params=best_params, quick=quick)
    if models:
        clfs = {k: v for k, v in clfs.items() if k in models}

    out_dir = Path(out_dir)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    metrics = []
    imputers = get_imputers(quick=quick)
    feature_selectors = get_feature_selectors()

    for name, clf in clfs.items():
        print(f"=== Model: {name} (Balance={balance}) ===")

        for strategy_name, imputer in imputers.items():
            for fs_name, fs in feature_selectors.items():

                for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):

                    if xai_only and fold > 1:
                        continue

                    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]

                    # imputacja
                    X_train_imp = imputer.fit_transform(X_train)
                    X_test_imp = imputer.transform(X_test)

                    # oversampling tylko na zbiorze treningowym
                    if balance:
                        smote = SMOTE(random_state=random_state)
                        X_train_imp, y_train = smote.fit_resample(X_train_imp, y_train)

                    # standaryzacja
                    scaler = StandardScaler().fit(X_train_imp)
                    X_train_s = scaler.transform(X_train_imp)
                    X_test_s = scaler.transform(X_test_imp)

                    # normalizacja
                    normalizer = SkMinMaxScaler()
                    X_train_p = normalizer.fit_transform(X_train_s)
                    X_test_p = normalizer.transform(X_test_s)

                    # selekcja cech
                    current_feature_names = list(original_feature_names)
                    if fs is not None:
                        fs.fit(X_train_p, y_train)
                        X_train_p = fs.transform(X_train_p)
                        X_test_p = fs.transform(X_test_p)

                        if hasattr(fs, "get_support"):
                            mask = fs.get_support()
                            current_feature_names = [n for n, kept in zip(original_feature_names, mask) if kept]

                    # trening i predykcja
                    clf.fit(X_train_p, y_train)

                    try:
                        y_scores = clf.predict_proba(X_test_p)[:, 1]
                    except Exception:
                        try:
                            y_scores = clf.decision_function(X_test_p)
                            y_scores = SkMinMaxScaler().fit_transform(y_scores.reshape(-1, 1)).ravel()
                        except Exception:
                            y_scores = clf.predict(X_test_p).astype(float)

                    # zapis wyników predykcji
                    pred_df = pd.DataFrame({
                        "index": test_idx,
                        "y_true": y_test,
                        "y_score": y_scores
                    })
                    pred_file = preds_dir / f"{name}_{strategy_name}_{fs_name}_balance{balance}_fold{fold}.csv"
                    pred_df.to_csv(pred_file, index=False)

                    # obliczanie metryk
                    met = compute_all_metrics(y_test, y_scores, threshold=0.5)
                    met.update({
                        "model": name,
                        "fold": fold,
                        "imputer": strategy_name,
                        "fs": fs_name,
                        "balance": balance
                    })
                    metrics.append(met)

                    # zapis modelu
                    model_folder = out_dir / "models" / name / f"{strategy_name}_{fs_name}_balance{balance}"
                    model_folder.mkdir(parents=True, exist_ok=True)
                    save_model(clf, model_folder / f"fold{fold}.joblib")

                    if fold == 1:
                        xai_dir = model_folder / "xai_data"
                        xai_dir.mkdir(parents=True, exist_ok=True)

                        np.save(xai_dir / "X_train_processed.npy", X_train_p)
                        np.save(xai_dir / "X_test_processed.npy", X_test_p)
                        np.save(xai_dir / "y_test.npy", y_test)
                        joblib.dump(current_feature_names, xai_dir / "feature_names.joblib")

    # w trybie XAI nienadpisywane sa glowne metryki
    if xai_only:
        print("--- XAI Mode: Skipping metrics merge ---")
        return None, None

    # scalanie wyników z istniejącymi
    dataset_name = Path(data_path).stem
    results_file = out_dir / f"{dataset_name}_metrics_per_fold.csv"
    new_metrics_df = pd.DataFrame(metrics)

    if results_file.exists():
        print(f"--- Merging results into {results_file.name} ---")
        old_metrics_df = pd.read_csv(results_file)
        # usuwanie stare wyniki dla tego samego ustawienia balance aby uniknąć duplikatów
        old_metrics_df = old_metrics_df[old_metrics_df['balance'] != balance]
        final_metrics_df = pd.concat([old_metrics_df, new_metrics_df], ignore_index=True)
    else:
        final_metrics_df = new_metrics_df

    final_metrics_df.to_csv(results_file, index=False)

    # generowanie podsumowania
    numeric_cols = final_metrics_df.select_dtypes(include=[np.number]).columns
    summary = final_metrics_df.groupby(["model", "balance"])[numeric_cols].agg(['mean', 'std']).reset_index()
    summary.to_csv(out_dir / f"{dataset_name}_metrics_summary.csv", index=False)

    print(f"Results saved to {out_dir}")
    return final_metrics_df, summary