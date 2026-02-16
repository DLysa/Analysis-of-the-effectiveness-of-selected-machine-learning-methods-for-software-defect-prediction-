import json
from pathlib import Path
import joblib


def load_best_params(config_path="configs/best_params.json"):

    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    return {}


def save_best_params(model_name: str, params: dict, out_path="configs/best_params.json"):

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        all_params = json.load(open(out_path))
    else:
        all_params = {}

    all_params[model_name] = params
    json.dump(all_params, open(out_path, "w"), indent=4)


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)
