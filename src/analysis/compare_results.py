import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve, auc

sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

BASE = Path(__file__).resolve().parents[2]
RESULTS_ROOT = BASE / "experiments" / "results"

rename_map = {
    "MLP_SK": "MLP (sklearn)",
    "MLP_TF": "MLP (TensorFlow)",
    "MLP_PT": "MLP (PyTorch)",
    "LogisticRegression": "Regresja Logistyczna",
    "RandomForest": "Las Losowy",
    "XGBoost": "XGBoost",
    "SVM": "SVM",
    "LightGBM": "LightGBM"
}

# Słownik do tłumaczenia metryk na wykresach
metrics_pl = {
    "accuracy": "Dokładność",
    "precision": "Precyzja",
    "recall": "Czułość",
    "f1_pos": "F1-Score",
    "roc_auc": "ROC AUC"
}

metrics = ["accuracy", "precision", "recall", "f1_pos", "roc_auc"]
model_order = [
    "RandomForest", "XGBoost", "LightGBM", "SVM",
    "LogisticRegression", "MLP_scikit-learn", "MLP_TENSORFLOW", "MLP_PyTorch"
]

def analyze_dataset(dataset_dir: Path):

    print(f"\n>>> Processing Dataset: {dataset_dir.name.upper()} <<<")

    metric_files = list(dataset_dir.glob("*_metrics_per_fold.csv"))
    if not metric_files:
        print(f"Skipping {dataset_dir.name}: No metrics file found.")
        return

    file_path = metric_files[0]
    df = pd.read_csv(file_path)

    # Preprocessing
    df["model"] = df["model"].map(rename_map).fillna(df["model"])

    # Konwersja na liczby
    for m in metrics:
        if m in df.columns:
            df[m] = pd.to_numeric(df[m], errors='coerce')

    # Filtrowanie modeli
    current_models = [m for m in model_order if m in df["model"].unique()]

    # Ścieżka do predykcji
    pred_dir = dataset_dir / "predictions"

    for balance_option in [True, False]:
        # Filtrujemy dane
        df_bal = df[df["balance"] == balance_option]
        if df_bal.empty:
            continue

        suffix_pl = "zbalansowane" if balance_option else "niezbalansowane"
        title_suffix = "(Zbalansowane)" if balance_option else "(Niezbalansowane)"
        str_balance = "True" if balance_option else "False"

        print(f"   -> Generating plots for: {suffix_pl}")

        agg_mean_bal = df_bal.groupby("model")[metrics].mean().reindex(current_models)
        agg_std_bal = df_bal.groupby("model")[metrics].std().reindex(current_models)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        x = np.arange(len(current_models))
        total_width = 0.8
        width = total_width / len(metrics)

        ax = axes[0]
        for i, metric in enumerate(metrics):
            if metric in agg_mean_bal:
                label_pl = metrics_pl.get(metric, metric)
                ax.bar(x + i*width - total_width/2 + width/2, agg_mean_bal[metric], width=width,
                       yerr=agg_std_bal[metric], capsize=3, label=label_pl)
        ax.set_xticks(x)
        ax.set_xticklabels(current_models, rotation=45, ha='right')
        ax.set_ylabel("Wartość")
        ax.set_title(f"Porównanie modeli {title_suffix}")
        ax.legend()

        ax = axes[1]
        heatmap_data = agg_mean_bal.rename(columns=metrics_pl)
        sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="Greens" if balance_option else "Reds", ax=ax, linewidths=.5)
        ax.set_title(f"Mapa ciepła wyników {title_suffix}")

        plt.tight_layout()
        plt.savefig(dataset_dir / f"2_wykres_slupkowy_mapa_ciepla_{suffix_pl}.png", dpi=300)
        plt.close()

        n_cols = 3
        n_metrics = len(metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten()
        for i, metric in enumerate(metrics):
            if metric in df_bal.columns:
                sns.boxplot(x="model", y=metric, data=df_bal, order=current_models, ax=axes[i],
                            palette="Set3", hue="model", legend=False)

                metric_name_pl = metrics_pl.get(metric, metric)
                axes[i].set_title(f"{metric_name_pl} {title_suffix}") # PL
                axes[i].set_xticks(range(len(current_models)))
                axes[i].set_xticklabels(current_models, rotation=45, ha='right')

        for j in range(i+1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.savefig(dataset_dir / f"3_wykresy_pudelkowe_{suffix_pl}.png", dpi=300) # PL filename
        plt.close()

        if pred_dir.exists():
            fig, ax = plt.subplots(figsize=(10, 8))
            colors = plt.cm.tab10(np.linspace(0, 1, len(current_models)))

            found_any = False
            for model, color in zip(current_models, colors):
                y_true_all = []
                y_score_all = []

                pred_files = list(pred_dir.glob(f"{model}_*balance{str_balance}*.csv"))

                for pf in pred_files:
                    try:
                        p = pd.read_csv(pf)
                        y_true_all.extend(p["y_true"].values)
                        y_score_all.extend(p["y_score"].values)
                    except: continue

                if len(y_true_all) > 0:
                    found_any = True
                    # Sortowanie
                    order = np.argsort(y_score_all)
                    y_true_all = np.array(y_true_all)[order]
                    y_score_all = np.array(y_score_all)[order]

                    fpr, tpr, _ = roc_curve(y_true_all, y_score_all)
                    roc_auc_val = auc(fpr, tpr)

                    nice_name = rename_map.get(model, model)
                    ax.plot(fpr, tpr, label=f"{nice_name} (AUC={roc_auc_val:.3f})", lw=2, color=color)

            if found_any:
                ax.plot([0, 1], [0, 1], "k--", lw=2)
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
                ax.set_xlabel("False Positive Rate (Odsetek fałszywych alarmów)") # PL
                ax.set_ylabel("True Positive Rate (Czułość)") # PL
                ax.set_title(f"Krzywe ROC {title_suffix} - {dataset_dir.name.upper()}") # PL
                ax.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(dataset_dir / f"1_krzywe_roc_{suffix_pl}.png", dpi=300) # PL filename
            plt.close()

    print(f"Finished {dataset_dir.name}")


if __name__ == "__main__":
    if not RESULTS_ROOT.exists():
        print(f"Error: Directory {RESULTS_ROOT} does not exist.")
        exit(1)

    for subfolder in RESULTS_ROOT.iterdir():
        if subfolder.is_dir() and subfolder.name not in ["predictions", "models"]:
            analyze_dataset(subfolder)

    print("\nAll datasets processed.")