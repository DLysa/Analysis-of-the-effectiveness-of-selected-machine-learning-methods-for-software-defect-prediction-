import pandas as pd
import numpy as np
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


NASA_SUMMARY = os.path.join(BASE_DIR, 'experiments', 'results', 'nasa', 'nasa_prepared_metrics_summary.csv')
AEEEM_SUMMARY = os.path.join(BASE_DIR, 'experiments', 'results', 'aeeem', 'aeeem_prepared_metrics_summary.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'experiments', 'results', 'latex_tables_final.txt')

METRICS = {
    'roc_auc': 'AUC',
    'f1_pos': 'F1',
    'mcc': 'MCC',
    'recall': 'Recall',
    'precision': 'Prec.',
    'p_at_20': 'P@20\%'
}

MODELS_ORDER = [
    'RandomForest',
    'LightGBM',
    'XGBoost',
    'LogisticRegression',
    'SVM',
    'MLP_scikit-learn',
    'MLP_PyTorch',
    'MLP_TENSORFLOW'
]

def clean_summary_df(df):
    df_clean = df.drop(0).copy()
    new_cols = ['model', 'balance']
    remaining_cols = df.columns[2:]
    for i, col_name in enumerate(remaining_cols):
        clean_name = col_name.split('.')[0]
        suffix = '_mean' if i % 2 == 0 else '_std'
        new_cols.append(f"{clean_name}{suffix}")
    df_clean.columns = new_cols
    for col in new_cols[2:]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    return df_clean

def generate_performance_table(df, label_suffix, caption):

    lines = []

    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")

    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{tab:{label_suffix}_results}}")
    lines.append("\\resizebox{\\textwidth}{!}{")

    col_def = "|l|" + "c|" * len(METRICS)
    lines.append(f"\\begin{{tabular}}{{{col_def}}}")

    lines.append("\\hline")

    # Nagłówek
    header = "\\textbf{Model} & " + " & ".join([f"\\textbf{{{v}}}" for v in METRICS.values()]) + " \\\\"
    lines.append(header)

    lines.append("\\hline")

    # Wiersze z danymi
    for model in MODELS_ORDER:
        curr = df[df['model'] == model]
        if curr.empty:
            continue

        escaped_model = model.replace('_', '\\_')
        row_str = f"{escaped_model}"

        for m_key in METRICS:
            col_mean = f"{m_key}_mean"
            col_std = f"{m_key}_std"

            if col_mean in df.columns:
                mean = curr[col_mean].values[0]
                std = curr[col_std].values[0]

                # Pogrubienie najlepszego wyniku w kolumnie
                max_val = df[col_mean].max()
                is_best = abs(mean - max_val) < 0.0001

                val_str = f"{mean:.3f} $\\pm$ {std:.3f}"
                if is_best:
                    row_str += f" & \\textbf{{{val_str}}}"
                else:
                    row_str += f" & {val_str}"
            else:
                row_str += " & -"

        lines.append(row_str + " \\\\")


    lines.append("\\hline")

    lines.append("\\end{tabular}")

    lines.append("}")

    lines.append("\\end{table}")

    return "\n".join(lines)

def run():
    print("Generowanie tabel LaTeX (Balanced i Imbalanced)...")

    try:

        if os.path.exists(NASA_SUMMARY):
            nasa_sum = clean_summary_df(pd.read_csv(NASA_SUMMARY))
        else:
            fallback = os.path.join(BASE_DIR, 'experiments', 'results', 'nasa_prepared_metrics_summary.csv')
            if os.path.exists(fallback):
                nasa_sum = clean_summary_df(pd.read_csv(fallback))
            else:
                print("Brak pliku NASA summary.")
                return

        if os.path.exists(AEEEM_SUMMARY):
            aeeem_sum = clean_summary_df(pd.read_csv(AEEEM_SUMMARY))
        else:
            fallback = os.path.join(BASE_DIR, 'experiments', 'results', 'aeeem_prepared_metrics_summary.csv')
            if os.path.exists(fallback):
                aeeem_sum = clean_summary_df(pd.read_csv(fallback))
            else:
                print("Brak pliku AEEEM summary.")
                return

        #FILTRACJA DANYCH

        # 1. Zbalansowane
        nasa_bal = nasa_sum[nasa_sum['balance'] == True]
        aeeem_bal = aeeem_sum[aeeem_sum['balance'] == True]

        # 2. Niezbalansowane
        nasa_imbal = nasa_sum[nasa_sum['balance'] == False]
        aeeem_imbal = aeeem_sum[aeeem_sum['balance'] == False]

    except Exception as e:
        print(f"Błąd wczytywania summary: {e}")
        return

    full_output = ""

    # GENEROWANIE TABEL ZBALANSOWANYCH
    full_output += "% ==========================================\n"
    full_output += "% TABELE ZBALANSOWANE (SMOTE)\n"
    full_output += "% ==========================================\n\n"

    t1 = generate_performance_table(nasa_bal, "nasa_balanced", "Performance metrics for NASA JM1 dataset (Balanced/SMOTE).")
    t2 = generate_performance_table(aeeem_bal, "aeeem_balanced", "Performance metrics for AEEEM dataset (Balanced/SMOTE).")

    full_output += t1 + "\n\n" + t2 + "\n\n"

    # GENEROWANIE TABEL NIEZBALANSOWANYCH
    full_output += "% ==========================================\n"
    full_output += "% TABELE NIEZBALANSOWANE (IMBALANCED)\n"
    full_output += "% ==========================================\n\n"

    t3 = generate_performance_table(nasa_imbal, "nasa_imbalanced", "Performance metrics for NASA JM1 dataset (Imbalanced).")
    t4 = generate_performance_table(aeeem_imbal, "aeeem_imbalanced", "Performance metrics for AEEEM dataset (Imbalanced).")

    full_output += t3 + "\n\n" + t4

    # ZAPIS
    print("\n" + "="*40)
    print("WYGENEROWANE TABELE (Podgląd fragmentu):")
    print("="*40)
    print(t3)

    with open(OUTPUT_FILE, 'w') as f:
        f.write(full_output)
    print(f"\n[INFO] Zapisano wszystkie 4 tabele w: {OUTPUT_FILE}")

if __name__ == "__main__":
    run()