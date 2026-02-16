
import matplotlib
matplotlib.use('Agg') # Tryb bezokienkowy

import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
import joblib
import warnings
from pathlib import Path
from sklearn.inspection import PartialDependenceDisplay


warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))


plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 12})

ALL_MODELS = [
    "RandomForest", "LightGBM", "XGBoost",
    "SVM", "LogisticRegression",
    "MLP_scikit-learn", "MLP_PyTorch", "MLP_TENSORFLOW"
]

BEST_MODELS = [
    "RandomForest", "LightGBM", "XGBoost"
]

FAST_PDP_MODELS = ["RandomForest", "LightGBM", "XGBoost", "rf", "xgb", "lgbm"]

def save_text_file(path, content):

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def run_shap_analysis(model, model_name, X_train, X_test, feature_names, out_dir):

    print(f"   -> SHAP: Obliczanie...")

    try:
        # OBLICZANIE WARTOŚCI SHAP
        shap_values_matrix = None
        X_test_matrix = None

        # Drzewa
        if model_name in ["RandomForest", "XGBoost", "LightGBM", "rf", "xgb", "lgbm"]:
            explainer = shap.TreeExplainer(model)
            try:
                shap_values_raw = explainer.shap_values(X_test, check_additivity=False)
            except Exception as e:
                print(f"      [Info] Próba bez check_additivity nieudana, próba standardowa. Błąd: {e}")
                shap_values_raw = explainer.shap_values(X_test)
        else:
            print(f"      (KernelExplainer - próbka 50)...")
            background = shap.kmeans(X_train, 50)
            if hasattr(model, "predict_proba"):
                pred_fn = model.predict_proba
            else:
                pred_fn = model.decision_function
            explainer = shap.KernelExplainer(pred_fn, background)
            shap_values_raw = explainer.shap_values(X_test[:50], nsamples=100)
            X_test = X_test[:50] # Dopasowanie X_test do wielkości próbki

        # STANDARYZACJA FORMATU DANYCH

        if isinstance(shap_values_raw, list):

            shap_values_matrix = shap_values_raw[1]
        else:
            shap_values_matrix = shap_values_raw

        if len(shap_values_matrix.shape) == 3:
            shap_values_matrix = shap_values_matrix[:, :, 1]

        shap_values_matrix = np.array(shap_values_matrix)
        X_test_matrix = np.array(X_test)

        # GENEROWANIE WYKRESÓ

        plt.close('all')
        plt.figure(figsize=(12, 10))
        shap.summary_plot(
            shap_values_matrix,
            X_test_matrix,
            feature_names=feature_names,
            plot_type="dot",
            show=False
        )
        plt.title(f"SHAP Summary (Global) - {model_name}", fontsize=16)
        plt.tight_layout()
        plt.savefig(out_dir / f"xai_shap_summary_{model_name}.png", dpi=300, bbox_inches='tight')
        plt.close('all')

        # Wykres 2
        plt.close('all')
        plt.figure(figsize=(12, 10))
        shap.summary_plot(
            shap_values_matrix,
            X_test_matrix,
            feature_names=feature_names,
            plot_type="bar",
            show=False
        )
        plt.title(f"SHAP Feature Importance - {model_name}", fontsize=16)
        plt.tight_layout()
        plt.savefig(out_dir / f"xai_shap_bar_{model_name}.png", dpi=300, bbox_inches='tight')
        plt.close('all')

        # ZAPIS WYNIKÓW LICZBOWYCH txt
        vals = np.abs(shap_values_matrix).mean(0)
        feature_importance = pd.DataFrame(list(zip(feature_names, vals)),
                                          columns=['feature', 'importance_shap'])
        feature_importance.sort_values(by=['importance_shap'], ascending=False, inplace=True)

        txt_path = out_dir / f"xai_shap_importance_{model_name}.txt"
        txt_content = f"SHAP Global Feature Importance for {model_name}\n"
        txt_content += "="*50 + "\n"
        txt_content += feature_importance.head(20).to_string(index=False)
        save_text_file(txt_path, txt_content)

        print(f"Zapisano SHAP (PNG + TXT).")

    except Exception as e:
        print(f"Błąd SHAP dla {model_name}: {e}")

def run_lime_analysis(model, model_name, X_train, X_test, y_test, feature_names, out_dir):
    print(f"   -> LIME: Obliczanie...")

    try:
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            class_names=['Clean', 'Defective'],
            mode='classification',
            discretize_continuous=True
        )

        preds = model.predict(X_test)
        tp_indices = np.where((y_test == 1) & (preds == 1))[0]
        fp_indices = np.where((y_test == 0) & (preds == 1))[0]

        cases = {}
        if len(tp_indices) > 0: cases["TruePositive"] = tp_indices[0]
        if len(fp_indices) > 0: cases["FalsePositive"] = fp_indices[0]

        lime_report = f"LIME Analysis Report for {model_name}\n" + "="*50 + "\n\n"

        for case_name, idx in cases.items():
            if hasattr(model, "predict_proba"):
                predict_fn = model.predict_proba
            else:
                continue

            exp = explainer.explain_instance(
                data_row=X_test[idx],
                predict_fn=predict_fn,
                num_features=10
            )

            # Wykres
            plt.close('all')
            plt.figure(figsize=(12, 4))
            exp.as_pyplot_figure()
            plt.title(f"LIME {case_name} (Idx: {idx}) - {model_name}", fontsize=14)
            plt.tight_layout()
            plt.savefig(out_dir / f"xai_lime_{model_name}_{case_name}.png", dpi=300, bbox_inches='tight')
            plt.close('all')

            # Raport tekstowy
            lime_report += f"Case: {case_name} (Index: {idx})\n"
            lime_report += f"Predicted Probabilities: {predict_fn(X_test[idx].reshape(1, -1))[0]}\n"
            lime_report += "Top Features & Weights:\n"
            for feature_rule, weight in exp.as_list():
                lime_report += f"  {feature_rule:<40} : {weight:.4f}\n"
            lime_report += "\n" + "-"*50 + "\n\n"

        save_text_file(out_dir / f"xai_lime_report_{model_name}.txt", lime_report)
        print(f"Zapisano LIME (PNG + TXT).")

    except Exception as e:
        print(f"Błąd LIME: {e}")

def run_pdp_analysis(model, model_name, X_train, feature_names, out_dir):

    print(f"PDP: Obliczanie")

    try:
        # Wybór cech
        if hasattr(model, "feature_importances_"):
            top_indices = np.argsort(model.feature_importances_)[-3:]
        elif hasattr(model, "coef_"):
            top_indices = np.argsort(np.abs(model.coef_[0]))[-3:]
        else:
            top_indices = [0, 1, 2]

        features_to_plot = [feature_names[i] for i in top_indices]
        X_train_df = pd.DataFrame(X_train, columns=feature_names)

        n_total = len(X_train_df)

        if model_name in FAST_PDP_MODELS:
            X_train_pdp = X_train_df
            n_samples = n_total
        else:
            n_samples = min(100, n_total)
            if n_total > n_samples:
                X_train_pdp = X_train_df.sample(n=n_samples, random_state=42)
            else:
                X_train_pdp = X_train_df

        plt.close('all')
        fig, ax = plt.subplots(figsize=(14, 5))

        PartialDependenceDisplay.from_estimator(
            model,
            X_train_pdp,
            features_to_plot,
            ax=ax,
            kind="average"
        )

        plt.suptitle(f"Partial Dependence - {model_name}", fontsize=16)
        plt.tight_layout()
        plt.savefig(out_dir / f"xai_pdp_{model_name}.png", dpi=300, bbox_inches='tight')
        plt.close('all')

        print(f"Zapisano PDP (tylko PNG).")

    except Exception as e:
        print(f"Błąd PDP: {e}")

def analyze_dataset_xai(dataset_name, results_root, model_list):
    print(f"\n=== XAI Analiza dla: {dataset_name} ===")

    potential_paths = [
        results_root / dataset_name / "models",
        results_root / "models"
    ]

    models_root = None
    for p in potential_paths:
        if p.exists():
            models_root = p
            break

    if not models_root:
        print(f"Nie znaleziono folderu 'models' w {results_root}.")
        return

    print(f"[INFO] Szukam modeli w: {models_root}")
    xai_out_root = results_root / dataset_name / "xai"
    xai_out_root.mkdir(parents=True, exist_ok=True)

    for model_name in model_list:
        found_model_dir = None
        for d in models_root.iterdir():
            if d.is_dir() and d.name.lower() == model_name.lower():
                found_model_dir = d
                break

        if not found_model_dir:
            continue

        target_subfolder = None
        for sub in found_model_dir.iterdir():
            if sub.is_dir() and "balanceTrue" in sub.name:
                target_subfolder = sub
                break

        if not target_subfolder:
            print(f"[SKIP] {model_name}: Brak wersji 'balanceTrue'")
            continue

        xai_data_dir = target_subfolder / "xai_data"
        model_path = target_subfolder / "fold1.joblib"

        if not (model_path.exists() and xai_data_dir.exists()):
            print(f"[SKIP] {model_name}: Znaleziono folder, ale brak danych XAI")
            continue

        print(f"\n--- Analiza: {model_name} ---")

        try:
            model = joblib.load(model_path)
            X_train = np.load(xai_data_dir / "X_train_processed.npy")
            X_test = np.load(xai_data_dir / "X_test_processed.npy")
            y_test = np.load(xai_data_dir / "y_test.npy")
            feature_names = joblib.load(xai_data_dir / "feature_names.joblib")

            run_shap_analysis(model, model_name, X_train, X_test, feature_names, xai_out_root)
            run_lime_analysis(model, model_name, X_train, X_test, y_test, feature_names, xai_out_root)
            run_pdp_analysis(model, model_name, X_train, feature_names, xai_out_root)

        except Exception as e:
            print(f"[ERROR] Błąd przy analizie {model_name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--best_models', action='store_true',
                        help="Analizuj tylko najlepsze modele (RF, XGB, LGBM)")
    args = parser.parse_args()

    if args.best_models:
        target_models = BEST_MODELS
        print("BEST MODELS ONLY <<<")
    else:
        target_models = ALL_MODELS
        print("ALL MODELS <<<")

    RESULTS_DIR = BASE_DIR / "experiments" / "results"

    analyze_dataset_xai("nasa", RESULTS_DIR, target_models)
    analyze_dataset_xai("aeeem", RESULTS_DIR, target_models)

    print("\n Zakończono XAI")