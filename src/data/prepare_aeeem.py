
import argparse
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Ustalanie głównego katalogu projektu
BASE_DIR = Path(__file__).resolve().parents[2]

# Dodanie root do sys.path
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

try:
    from src.utils.preprocessing import preprocess_features
except ImportError:
    print("Nie można zaimportować src.utils.preprocessing.")
    sys.exit(1)


def prepare_aeeem(input_path: str, output_path: str):
    input_path = Path(input_path)
    output_path = Path(output_path)

    print(f"[INFO] Wczytywanie surowych danych AEEEM: {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {input_path}")

    df = pd.read_csv(input_path)

    # Sprawdzenie czy mamy etykietę
    if "defective" not in df.columns:
        raise ValueError("Brak kolumny 'defective'. Upewnij się, że używasz pliku z combine.py")

    #CZYSZCZENIE DANYCH

    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]


    metadata_cols = ["classname", "project_name"]
    df_clean = df.drop(columns=[c for c in metadata_cols if c in df.columns])

    for col in df_clean.columns:
        if col != 'defective':
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # Rozdzielanie cechy i etykietę
    features = df_clean.drop(columns=["defective"])

    # Wybieramy tylko kolumny numeryczne (na wypadek gdyby coś zostało)
    features = features.select_dtypes(include=[np.number])

    print(f"Metryki przed preprocessingiem: {features.shape[1]}")

    # 4. Preprocessing
    features = preprocess_features(features)

    print(f"Metryki po preprocessingu: {features.shape[1]}")

    # 5. Łączenie z powrotem
    df_final = pd.concat([features, df_clean["defective"]], axis=1)

    # 6. Uzupełnianie ewentualnych braków
    df_final = df_final.fillna(df_final.median(numeric_only=True))

    # Zapis
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)

    print(f"Dane przygotowane i zapisane do: {output_path}")
    print(f"Liczba rekordów: {len(df_final)}")


if __name__ == "__main__":
    # Domyślne ścieżki
    DEFAULT_INPUT = BASE_DIR / "data" / "raw" / "aeeem" / "AEEEM_combined.csv"
    DEFAULT_OUTPUT = BASE_DIR / "data" / "processed" / "aeeem_prepared.csv"

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="Ścieżka do pliku wejściowego CSV")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Ścieżka do pliku wyjściowego CSV")
    args = ap.parse_args()

    prepare_aeeem(args.input, args.output)