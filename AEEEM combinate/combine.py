import pandas as pd
from pathlib import Path
import sys

def combine_aeeem_files():
    base_dir = Path(__file__).resolve().parent
    input_dir = base_dir / "to_combine"
    output_dir = base_dir / "done"

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_files = list(input_dir.glob("*.csv"))

    if not csv_files:
        print("[ERROR] Nie znaleziono plików .csv w folderze 'to_combine'!")
        sys.exit(1)

    dfs = []

    possible_labels = ['bugs', 'class', 'bug', 'defects', 'label', 'numberOfBugs']

    for file_path in csv_files:
        print(f"Processing: {file_path.name}...")
        try:

            df = pd.read_csv(file_path, sep=';')
            df.columns = df.columns.str.strip().str.replace(':', '', regex=False)

            df = df.dropna(axis=1, how='all')

            df["project_name"] = file_path.stem

            target_col = None
            for candidate in possible_labels:
                match = next((col for col in df.columns if col.lower() == candidate.lower()), None)
                if match:
                    target_col = match
                    break

            if target_col:
                print(f"Znaleziono etykietę w kolumnie: '{target_col}'")

                df['defective'] = pd.to_numeric(df[target_col], errors='coerce').fillna(0).apply(lambda x: 1 if x > 0 else 0)

                cols_to_drop = [c for c in df.columns if 'bugs' in c.lower() and c != 'defective']
                if cols_to_drop:
                    print(f"Usuwanie kolumn zdradzających wynik: {cols_to_drop}")
                    df.drop(columns=cols_to_drop, inplace=True)

                dfs.append(df)
            else:
                print(f"W pliku {file_path.name} po naprawie separatora nadal nie znaleziono kolumny 'bugs'!")
                print(f"Dostępne kolumny: {list(df.columns)}")

        except Exception as e:
            print(f"Błąd przy pliku {file_path.name}: {e}")

    if dfs:
        full_df = pd.concat(dfs, ignore_index=True)

        # Przesunięcie 'defective' na koniec
        if 'defective' in full_df.columns:
            cols = [c for c in full_df.columns if c != 'defective'] + ['defective']
            full_df = full_df[cols]

        output_file = output_dir / "AEEEM_combined.csv"
        full_df.to_csv(output_file, index=False)
        print("\n" + "="*40)
        print(f"[SUCCESS] Utworzono plik: {output_file}")
        print(f"Liczba wierszy: {len(full_df)}")
        print(f"Liczba kolumn: {len(full_df.columns)}")
        print("="*40)
    else:
        print("\n[FAIL] Nie udało się przetworzyć żadnego pliku.")

if __name__ == "__main__":
    combine_aeeem_files()