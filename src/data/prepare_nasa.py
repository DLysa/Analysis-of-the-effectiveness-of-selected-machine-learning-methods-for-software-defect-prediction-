import argparse
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# ustawienie ścieżki projektu
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

try:
    from src.utils.preprocessing import preprocess_features
except ImportError:
    sys.exit("Brak modułu src.utils.preprocessing.")

def prepare_nasa(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Brak pliku wejściowego: {input_path}")

    print(f"Wczytywanie NASA: {input_path}")
    df = pd.read_csv(input_path)

    # identyfikacja kolumny targetu
    possible_labels = ["defective", "Defective", "bug", "Bug", "bugs", "faulty", "defects"]
    label_col = next((col for col in df.columns if col in possible_labels), None)

    if label_col is None:
        raise ValueError(f"Nie znaleziono etykiety. Dostępne: {list(df.columns)}")

    df = df.rename(columns={label_col: "defective"})

    df.replace('?', np.nan, inplace=True)

    # konwersja targetu na int (jeśli jest bool/object)
    if df['defective'].dtype == 'object':
        df['defective'] = df['defective'].map({'Y': 1, 'N': 0, 'True': 1, 'False': 0}).fillna(0)
    df['defective'] = df['defective'].astype(int)

    # wymuszenie typów numerycznych dla cech
    for col in df.columns:
        if col != 'defective':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    features = df.drop(columns=["defective"]).select_dtypes(include=[np.number])
    target = df["defective"]

    # preprocessing zewnętrzny (korelacja, stałe kolumny)
    features = preprocess_features(features)

    df_final = pd.concat([features, target], axis=1)

    # uzupełnianie braków medianą
    df_final.fillna(df_final.median(numeric_only=True), inplace=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)
    print(f"Zapisano: {output_path} | Rekordów: {len(df_final)} | Cech: {df_final.shape[1]-1}")

if __name__ == "__main__":
    default_in = BASE_DIR / "data" / "raw" / "nasa" / "SDP_dataset.csv"
    default_out = BASE_DIR / "data" / "processed" / "nasa_prepared.csv"

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(default_in))
    parser.add_argument("--output", default=str(default_out))
    args = parser.parse_args()

    prepare_nasa(args.input, args.output)