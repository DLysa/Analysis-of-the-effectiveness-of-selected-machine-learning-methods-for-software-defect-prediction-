import argparse
import sys
import os
from pathlib import Path

# konfiguracja ścieżki projektu
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.models.training import run_experiment

def cleanup_results(out_dir, data_path):
    dataset_name = Path(data_path).stem
    out_path = Path(out_dir)

    files = [
        out_path / f"{dataset_name}_metrics_per_fold.csv",
        out_path / f"{dataset_name}_metrics_summary.csv"
    ]

    for f in files:
        if f.exists():
            try:
                os.remove(f)
                print(f"[CLEAN] Usunięto: {f.name}")
            except OSError as e:
                print(f"[WARN] Błąd usuwania {f.name}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--params', required=True)
    parser.add_argument('--out', default='experiments/results/')
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--quick', action='store_true')

    # konfiguracja trybów
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--balance', action='store_true', help="Tylko SMOTE")
    group.add_argument('--full', action='store_true', help="Zbalansowane i niezbalansowane")

    parser.add_argument('--clean', action='store_true')
    parser.add_argument('--xai_only', action='store_true', help="Generuj dane XAI (bez nadpisywania metryk)")

    args = parser.parse_args()

    # zabezpieczenie danych przy trybie XAI
    if args.clean:
        if args.xai_only:
            print("[INFO] Tryb XAI: Pomijam czyszczenie wyników.")
        else:
            cleanup_results(args.out, args.data)

    # ustalenie trybu balansowania
    if args.full:
        balance_modes = [True, False]
    elif args.balance:
        balance_modes = [True]
    else:
        balance_modes = [False]

    for balance in balance_modes:
        print(f"\n>>> Start eksperymentu (Balance={balance}) ...")
        run_experiment(
            data_path=args.data,
            params_path=args.params,
            out_dir=args.out,
            n_splits=args.n_splits,
            models=args.models,
            quick=args.quick,
            balance=balance,
            xai_only=args.xai_only
        )

    print("\n[DONE] Eksperymenty zakończone.")