import pandas as pd
from pathlib import Path

paths = [
    Path("experiments/results/nasa/nasa_imbalanced.csv"),
    Path("experiments/results/aeeem/aeeem_imbalanced.csv")
]

for p in paths:
    print(f"\n--- Sprawdzam plik: {p} ---")
    if not p.exists():
        print("Plik nie istnieje!")
        continue

    df = pd.read_csv(p)


    if 'balance' in df.columns:
        counts = df['balance'].value_counts()
        print("Znalezione typy treningu:")
        print(counts)

        if len(counts) > 1:
            print("asz zarówno Balanced jak i Imbalanced")
        else:
            print("Masz tylko jeden typ danych")
    else:
        print("Brak kolumny 'balance' w pliku.")