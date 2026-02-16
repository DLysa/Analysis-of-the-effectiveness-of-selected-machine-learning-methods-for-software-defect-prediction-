import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from math import pi
from sklearn.calibration import calibration_curve


sns.set_theme(style="whitegrid")
BASE = Path(__file__).resolve().parents[2]
RESULTS_ROOT = BASE / "experiments" / "results"

# Mapowanie nazw na polski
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

def plot_radar_chart(dataset_dir, df, top_n=3):

    df = df[df['balance'] == True].copy()

    metrics_to_plot = ['roc_auc', 'f1_pos', 'recall', 'precision', 'accuracy']

    labels = ['AUC', 'F1-Score', 'Czułość', 'Precyzja', 'Dokładność']

    df_agg = df.groupby("model")[metrics_to_plot].mean().reset_index()

    top_models = df_agg.sort_values("roc_auc", ascending=False).head(top_n)["model"].tolist()
    df_plot = df_agg[df_agg["model"].isin(top_models)].set_index("model")

    N = len(labels)


    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)


    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    # Osie X
    plt.xticks(angles[:-1], labels, fontsize=12)

    # Oś Y
    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"], color="grey", size=10)
    plt.ylim(0, 1)

    colors = sns.color_palette("bright", n_colors=top_n)

    for i, model in enumerate(top_models):
        values = df_plot.loc[model].tolist()
        values += values[:1] # Domknięcie koła

        nice_name = rename_map.get(model, model)
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=nice_name, color=colors[i])
        ax.fill(angles, values, color=colors[i], alpha=0.1)

    plt.title(f"Profil {top_n} Najlepszych Modeli - {dataset_dir.name.upper()}", size=15, y=1.1) # PL
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))


    out_file = dataset_dir / "final_1_wykres_radarowy.png"
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   -> Saved Radar Chart for {top_n} best models.")

def plot_calibration_curve(dataset_dir, df, top_n=3):

    pred_dir = dataset_dir / "predictions"
    if not pred_dir.exists(): return

    df_agg = df[df['balance']==True].groupby("model")["roc_auc"].mean().reset_index()
    top_models = df_agg.sort_values("roc_auc", ascending=False).head(top_n)["model"].tolist()

    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], "k:", label="Idealna kalibracja") # PL

    colors = sns.color_palette("bright", n_colors=top_n)

    for i, model in enumerate(top_models):
        pred_files = list(pred_dir.glob(f"{model}_*balanceTrue*.csv"))

        y_true_all = []
        y_prob_all = []

        for pf in pred_files:
            try:
                p = pd.read_csv(pf)
                y_true_all.extend(p["y_true"].values)
                y_prob_all.extend(p["y_score"].values)
            except: continue

        if len(y_true_all) > 0:
            prob_true, prob_pred = calibration_curve(y_true_all, y_prob_all, n_bins=10)
            nice_name = rename_map.get(model, model)
            plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label=nice_name, color=colors[i])

    plt.ylabel("Frakcja pozytywnych (Rzeczywista)") # PL
    plt.xlabel("Średnia predykcja (Pewność)") # PL
    plt.title(f"Krzywe Kalibracji (Wiarygodność) - {dataset_dir.name.upper()}", fontsize=14) # PL
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.5)

    out_file = dataset_dir / "final_2_krzywa_kalibracji.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f" Saved Calibration Curve.")

def main():
    if not RESULTS_ROOT.exists():
        print("Results folder not found.")
        return

    for subfolder in RESULTS_ROOT.iterdir():
        if subfolder.is_dir() and subfolder.name not in ["predictions", "models"]:
            print(f"\n--- Final Showcase for: {subfolder.name.upper()} ---")

            metric_files = list(subfolder.glob("*_metrics_per_fold.csv"))
            if not metric_files: continue

            df = pd.read_csv(metric_files[0])

            #  Radar Chart
            plot_radar_chart(subfolder, df, top_n=3)

            #  Calibration Curve
            plot_calibration_curve(subfolder, df, top_n=3)

    print("\n✅ Final showcase plots generated.")

if __name__ == "__main__":
    main()