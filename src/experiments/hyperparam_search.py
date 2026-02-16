import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.models.hyperparameter_search import run_hyperparameter_search

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/nasa_prepared.csv")
    ap.add_argument("--out", default="experiments/hyperparam_search/")

    # argumenty zachowane dla kompatybilności CLI
    ap.add_argument("--method", choices=["grid", "random"], default="grid")
    ap.add_argument("--n_iter", type=int, default=20)
    ap.add_argument("--model", type=str, default=None)

    args = ap.parse_args()

    # uruchomienie procedury strojenia
    run_hyperparameter_search(args.data, args.out)