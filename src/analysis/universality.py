import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Konfiguracja stylu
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

def load_data(dataset_name):
    folder = RESULTS_ROOT / dataset_name
    files = list(folder.glob("*_metrics_per_fold.csv"))
    if not files: return None

    df = pd.read_csv(files[0])

    if 'balance' in df.columns:
        df = df[df['balance'] == True]


    df_agg = df.groupby("model")["roc_auc"].mean().reset_index()

    df_agg["model"] = df_agg["model"].map(rename_map).fillna(df_agg["model"])
    df_agg["Dataset"] = dataset_name.upper()

    return df_agg

def plot_universality_suite():
    print("--- Generating Final Universality Suite ---")

    # 1. Dane
    df_nasa = load_data("nasa")
    df_aeeem = load_data("aeeem")

    if df_nasa is None or df_aeeem is None:
        print("Missing data.")
        return


    full_df = pd.concat([df_nasa, df_aeeem], ignore_index=True)

    df_wide = full_df.pivot(index="model", columns="Dataset", values="roc_auc")
    df_wide = df_wide.dropna() # Tylko modele wspólne dla obu baz

    #Rankingi
    df_wide["Rank_NASA"] = df_wide["NASA"].rank(ascending=False)
    df_wide["Rank_AEEEM"] = df_wide["AEEEM"].rank(ascending=False)
    df_wide["Mean_Rank"] = (df_wide["Rank_NASA"] + df_wide["Rank_AEEEM"]) / 2

    # Sortowanie wg najlepszego średniego wyniku
    df_wide = df_wide.sort_values("Mean_Rank")
    sorted_models = df_wide.index.tolist()

    # WYKRES 1: Grouped Bar Chart
    plt.figure(figsize=(12, 6))

    ax = sns.barplot(data=full_df, x="model", y="roc_auc", hue="Dataset",
                     order=sorted_models, palette="muted", edgecolor="black")

    plt.ylim(0.5, 1.0)
    plt.title("Spójność wyników: ROC-AUC w zbiorach danych (Dane zbalansowane)", fontsize=14)
    plt.ylabel("Wynik ROC-AUC", fontsize=12)
    plt.xlabel("Model (Posortowane wg rankingu)", fontsize=12)
    plt.legend(title="Zbiór danych", loc='lower right')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "analiza_4_porownanie_zgrupowane.png", dpi=300)
    plt.close()
    print("Grouped Comparison Chart saved.")

    # WYKRES 2: Scatter Plot
    plt.figure(figsize=(9, 9))

    sns.scatterplot(data=df_wide, x="NASA", y="AEEEM", s=200,
                    hue=df_wide.index, palette="tab10", legend=False, edgecolor='black')

    for model in df_wide.index:
        plt.text(df_wide.loc[model, "NASA"] + 0.003,
                 df_wide.loc[model, "AEEEM"] + 0.003,
                 model, fontsize=11, fontweight='bold', alpha=0.8)

    lim_min = min(df_wide["NASA"].min(), df_wide["AEEEM"].min()) - 0.05
    lim_max = max(df_wide["NASA"].max(), df_wide["AEEEM"].max()) + 0.05

    plt.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', alpha=0.3)
    plt.xlim(lim_min, lim_max)
    plt.ylim(lim_min, lim_max)

    plt.title("Mapa uniwersalności", fontsize=14)
    plt.xlabel("NASA ROC-AUC", fontsize=12)
    plt.ylabel("AEEEM ROC-AUC", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()

    plt.savefig(RESULTS_ROOT / "analiza_5_rozrzut_uniwersalnosci.png", dpi=300)
    plt.close()
    print(" Scatter Plot saved.")

    # WYKRES 3: Horizontal Ranking
    plt.figure(figsize=(10, 6))
    plot_data = df_wide.reset_index()

    ax = sns.barplot(x="Mean_Rank", y="model", data=plot_data,
                     palette="muted", edgecolor="black")

    plt.title("Ostateczny ranking: Średnia pozycja w zbiorach", fontsize=14)
    plt.xlabel("Średnia ranga (Im mniej tym lepiej)", fontsize=12)
    plt.ylabel("Model", fontsize=12)
    plt.xlim(0, len(plot_data) + 1)

    for i, v in enumerate(plot_data["Mean_Rank"]):
        ax.text(v + 0.1, i, f"{v:.1f}", color='black', va='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "analiza_6_sredni_ranking_poziomy.png", dpi=300)
    plt.close()
    print("✅ Horizontal Ranking Chart saved.")

if __name__ == "__main__":
    plot_universality_suite()