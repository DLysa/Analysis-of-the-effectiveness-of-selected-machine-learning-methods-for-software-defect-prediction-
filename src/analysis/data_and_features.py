import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from sklearn.preprocessing import MinMaxScaler

sns.set_theme(style="whitegrid")
BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "processed"
RESULTS_DIR = BASE / "experiments" / "results"

def plot_class_balance(df, target_col, dataset_name, out_dir):
    plt.figure(figsize=(6, 5))
    counts = df[target_col].value_counts()

    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, palette="viridis")

    plt.title(f"Rozkład Klas - {dataset_name.upper()}", fontsize=14) # PL
    plt.xlabel("Klasa (0=Poprawny, 1=Defekt)", fontsize=12) # PL
    plt.ylabel("Liczba próbek", fontsize=12) # PL
    plt.xticks([0, 1], ['Poprawny (0)', 'Defekt (1)']) # PL

    for container in ax.containers:
        ax.bar_label(container, fmt='%d', padding=3)

    plt.tight_layout()
    plt.savefig(out_dir / "0_rozklad_klas_slupkowy.png", dpi=300)
    plt.close()

def plot_class_pie_chart(df, target_col, dataset_name, out_dir):
    plt.figure(figsize=(6, 6))
    counts = df[target_col].value_counts()
    labels = ['Poprawny (0)', 'Defekt (1)'] # PL

    plt.pie(counts, labels=labels, autopct='%1.1f%%', startangle=140, colors=['#66b3ff','#ff9999'])
    plt.title(f"Niezbalansowanie Klas - {dataset_name.upper()}") # PL

    plt.tight_layout()
    plt.savefig(out_dir / "0_rozklad_klas_kolowy.png", dpi=300)
    plt.close()

def plot_correlation_heatmap(df, target_col, dataset_name, out_dir):
    plt.figure(figsize=(10, 8))

    df_num = df.select_dtypes(include=[np.number])

    if df_num.shape[1] > 20:
        corr_target = df_num.corr()[target_col].abs().sort_values(ascending=False)
        top_features = corr_target.head(16).index # 15 cech + target
        df_num = df_num[top_features]

    corr = df_num.corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm", fmt=".2f")
    plt.title(f"Korelacja Cech - {dataset_name.upper()}") # PL
    plt.tight_layout()

    plt.savefig(out_dir / "analiza_2_korelacja_cech.png", dpi=300)
    plt.close()

def plot_feature_importance(df, target_col, dataset_name, out_dir):
    from sklearn.ensemble import RandomForestClassifier

    X = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    y = df[target_col]

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index, legend=False, palette="magma")
    plt.title(f"Top 15 Najważniejszych Cech - {dataset_name.upper()}") # PL
    plt.xlabel("Ważność cechy (Gini Importance)") # PL
    plt.tight_layout()
    # Zmieniona nazwa pliku na polski
    plt.savefig(out_dir / "analiza_3_waznosc_cech.png", dpi=300)
    plt.close()

def plot_box_distribution(df, target_col, dataset_name, out_dir):

    X = df.drop(columns=[target_col]).select_dtypes(include=[np.number])

    features_to_plot = X.columns[:10] # Pierwsze 10 cech
    X_plot = X[features_to_plot]

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_plot), columns=X_plot.columns)

    plt.figure(figsize=(12, 6))
    sns.boxplot(data=X_scaled, palette="Set2")
    plt.xticks(rotation=45)
    plt.title(f"Rozkład Cech (Znormalizowany) - {dataset_name.upper()}") # PL
    plt.tight_layout()
    plt.savefig(out_dir / "analiza_1_wykres_pudelkowy.png", dpi=300)
    plt.close()

    # DRUKOWANIE
    print(f"\n>>> STATYSTYKI DO TABELI LATEX ({dataset_name}) <<<")
    cols_to_print = X.columns[:5]
    print("Cecha & Min & Mediana & Średnia & Max & Odchylenie std. \\\\ \\hline")
    for col in cols_to_print:
        desc = X[col].describe()
        col_tex_name = col.replace('_', '\\_')
        print(f"{col_tex_name} & {desc['min']:.1f} & {desc['50%']:.1f} & {desc['mean']:.1f} & {desc['max']:.1f} & {desc['std']:.1f} \\\\ \\hline")

    print("KONIEC STATYSTYK\n")


def analyze_dataset_file(dataset_path):
    try:
        df = pd.read_csv(dataset_path)
        dataset_name = dataset_path.stem
        short_name = "nasa" if "nasa" in dataset_name.lower() else "aeeem"
        target = "defective"
        if target not in df.columns:
            if "defects" in df.columns:
                target = "defects"
                df[target] = df[target].apply(lambda x: 1 if str(x).lower() in ['true', '1'] else 0)
                df.rename(columns={"defects": "defective"}, inplace=True)
                target = "defective"
            else:
                print(f"Skipping {dataset_name} - no target found")
                return

        out_dir = RESULTS_DIR / short_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Processing {short_name}...")

        # Wykresy
        plot_class_balance(df, target, short_name, out_dir)
        plot_class_pie_chart(df, target, short_name, out_dir)
        plot_correlation_heatmap(df, target, short_name, out_dir)
        plot_feature_importance(df, target, short_name, out_dir)

        plot_box_distribution(df, target, short_name, out_dir)

        print(f"✅ Done for {short_name}")

    except Exception as e:
        print(f"Error processing {dataset_path}: {e}")

if __name__ == "__main__":
    for file in DATA_DIR.glob("*.csv"):
        analyze_dataset_file(file)