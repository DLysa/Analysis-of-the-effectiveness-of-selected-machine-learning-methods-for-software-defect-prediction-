import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix
from scipy.stats import wilcoxon
import warnings


warnings.filterwarnings("ignore")
sns.set_theme(style="white")
BASE = Path(__file__).resolve().parents[2]
RESULTS_ROOT = BASE / "experiments" / "results"

# Mapowanie nazw
rename_map = {
    "MLP_SK": "MLP (sklearn)",
    "MLP_TF": "MLP (TF)",
    "MLP_PT": "MLP (Torch)",
    "LogisticRegression": "Regresja Logistyczna", # PL
    "RandomForest": "Las Losowy", # PL
    "XGBoost": "XGBoost",
    "SVM": "SVM",
    "LightGBM": "LightGBM"
}

def plot_pr_curve(dataset_dir, models, pred_dir, balance_val):
    suffix_pl = "zbalansowane" if balance_val else "niezbalansowane"
    title_suffix = "(Zbalansowane)" if balance_val else "(Niezbalansowane)"

    str_balance = "True" if balance_val else "False"

    plt.figure(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    found_any = False
    for model, color in zip(models, colors):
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
            precision, recall, _ = precision_recall_curve(y_true_all, y_score_all)
            pr_auc = auc(recall, precision)

            nice_name = rename_map.get(model, model)
            plt.plot(recall, precision, label=f"{nice_name} (AUC={pr_auc:.3f})", lw=2, color=color)

    if found_any:
        plt.xlabel("Czułość (Recall)") # PL
        plt.ylabel("Precyzja (Precision)") # PL
        plt.title(f"Krzywe Precyzja-Czułość {title_suffix} - {dataset_dir.name.upper()}") # PL
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_file = dataset_dir / f"zaawansowane_krzywe_pr_{suffix_pl}.png"
        plt.savefig(output_file, dpi=300)
        print(f"   -> Saved PR Curves ({suffix_pl})")
    else:
        print(f"   -> No prediction files found for {suffix_pl} PR curves.")
    plt.close()

def plot_confusion_matrices(dataset_dir, models, pred_dir, balance_val):
    suffix_pl = "zbalansowane" if balance_val else "niezbalansowane"
    title_suffix = "(Zbalansowane)" if balance_val else "(Niezbalansowane)"

    str_balance = "True" if balance_val else "False"

    top_models = list(models)[:4]

    fig, axes = plt.subplots(1, len(top_models), figsize=(5 * len(top_models), 4))
    if len(top_models) == 1: axes = [axes]

    found_any = False
    for ax, model in zip(axes, top_models):
        pred_files = list(pred_dir.glob(f"{model}_*balance{str_balance}*.csv"))
        y_true_all = []
        y_pred_all = []

        for pf in pred_files:
            try:
                p = pd.read_csv(pf)
                y_true_all.extend(p["y_true"].values)
                y_pred_all.extend((p["y_score"].values >= 0.5).astype(int))
            except: continue

        if len(y_true_all) > 0:
            found_any = True
            cm = confusion_matrix(y_true_all, y_pred_all)

            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
            nice_name = rename_map.get(model, model)
            ax.set_title(f"{nice_name}")
            ax.set_xlabel("Przewidziano") # PL
            ax.set_ylabel("Rzeczywiste") # PL
            ax.set_xticklabels(["Poprawny", "Defekt"]) # PL
            ax.set_yticklabels(["Poprawny", "Defekt"]) # PL
        else:
            ax.axis('off')

    if found_any:
        plt.suptitle(f"Macierze Pomyłek {title_suffix} - {dataset_dir.name.upper()}") # PL
        plt.tight_layout()

        output_file = dataset_dir / f"zaawansowane_macierze_pomylek_{suffix_pl}.png"
        plt.savefig(output_file, dpi=300)
        print(f"   -> Saved Confusion Matrices ({suffix_pl})")
    plt.close()

def plot_statistical_significance(dataset_dir, df_metrics, balance_val):
    suffix_pl = "zbalansowane" if balance_val else "niezbalansowane"
    title_suffix = "(Zbalansowane)" if balance_val else "(Niezbalansowane)"

    df_filtered = df_metrics[df_metrics['balance'] == balance_val].copy()

    if df_filtered.empty:
        return

    # Agregacja
    df_grouped = df_filtered.groupby(['fold', 'model'])['roc_auc'].mean().reset_index()

    try:
        pivot = df_grouped.pivot(index="fold", columns="model", values="roc_auc")
    except ValueError:
        print(f"{suffix_pl} check duplicates")
        return

    models = pivot.columns
    n = len(models)
    p_values = np.ones((n, n))

    for i in range(n):
        for j in range(n):
            if i == j: continue
            try:
                stat, p = wilcoxon(pivot.iloc[:, i], pivot.iloc[:, j])
                p_values[i, j] = p
            except Exception:
                p_values[i, j] = 1.0

    mask = np.triu(np.ones_like(p_values, dtype=bool))

    plt.figure(figsize=(10, 8))
    nice_labels = [rename_map.get(m, m) for m in models]

    sns.heatmap(p_values, mask=mask, annot=True, fmt=".3f",
                cmap="Greens_r", vmin=0, vmax=0.1,
                cbar_kws={'label': 'Wartość p (Test Wilcoxona)'}) # PL

    plt.title(f"Istotność Statystyczna {title_suffix} - {dataset_dir.name.upper()}") # PL
    plt.xticks(np.arange(n) + 0.5, nice_labels, rotation=45, ha='right')
    plt.yticks(np.arange(n) + 0.5, nice_labels, rotation=0)
    plt.tight_layout()

    output_file = dataset_dir / f"zaawansowane_statystyki_wilcoxon_{suffix_pl}.png"
    plt.savefig(output_file, dpi=300)
    print(f" Saved Wilcoxon Stats ({suffix_pl})")
    plt.close()

def analyze_advanced(dataset_dir: Path):
    print(f" Generating Advanced Plots for: {dataset_dir.name} ")

    metric_files = list(dataset_dir.glob("*_metrics_per_fold.csv"))
    if not metric_files:
        print("  No metrics file found.")
        return

    df = pd.read_csv(metric_files[0])

    models_available = df["model"].unique()

    pred_dir = dataset_dir / "predictions"
    available_balances = df['balance'].unique()

    for balance_val in available_balances:
        suffix_pl = "zbalansowane" if balance_val else "niezbalansowane"
        print(f"Processing {suffix_pl} data...")

        if pred_dir.exists():
            plot_pr_curve(dataset_dir, models_available, pred_dir, balance_val)
            plot_confusion_matrices(dataset_dir, models_available, pred_dir, balance_val)

        plot_statistical_significance(dataset_dir, df, balance_val)

    print(f"Advanced plots finished for {dataset_dir.name}\n")

if __name__ == "__main__":
    if not RESULTS_ROOT.exists():
        print("Results folder not found.")
        exit(1)
    for subfolder in RESULTS_ROOT.iterdir():
        if subfolder.is_dir() and subfolder.name not in ["predictions", "models"]:
            analyze_advanced(subfolder)