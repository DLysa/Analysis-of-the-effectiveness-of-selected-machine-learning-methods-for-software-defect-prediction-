from typing import Dict, Any, Optional
import numpy as np

# === Klasyczne modele ===
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

# === TensorFlow wrapper ===
try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.optimizers import Adam
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

# === PyTorch wrapper ===
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TorchMLP(BaseEstimator, ClassifierMixin):
    """Wrapper na PyTorch MLP zgodny z API sklearn."""
    def __init__(self, input_dim=None, hidden_dim=64, epochs=20, lr=1e-3, batch_size=32, device=None):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch and torch.cuda.is_available() else "cpu")
        self.model_ = None

    def _build_model(self, dim_in):
        return nn.Sequential(
            nn.Linear(dim_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, max(8, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(8, self.hidden_dim // 2), 1),
            nn.Sigmoid()
        ).to(self.device)

    def fit(self, X, y):
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32).reshape(-1, 1)

        self.model_ = self._build_model(X.shape[1])
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr)

        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X):
        self.model_.eval()
        X_t = torch.from_numpy(np.array(X, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            probs = self.model_(X_t).cpu().numpy().ravel()
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class KerasMLP(BaseEstimator, ClassifierMixin):
    """Wrapper na Keras MLP zgodny z API sklearn."""
    def __init__(self, input_dim=None, hidden_layers=(64, 32), epochs=20, batch_size=32, lr=1e-3, verbose=0):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.verbose = verbose
        self.model_ = None

    def _build_model(self, dim_in):
        model = Sequential()
        model.add(Input(shape=(dim_in,)))
        for h in self.hidden_layers:
            model.add(Dense(h, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer=Adam(learning_rate=self.lr), loss="binary_crossentropy")
        return model

    def fit(self, X, y):
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        self.model_ = self._build_model(X.shape[1])
        self.model_.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, verbose=self.verbose)
        return self

    def predict_proba(self, X):
        probs = self.model_.predict(np.array(X, dtype=np.float32), verbose=0).ravel()
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_model(name: str, params: Optional[Dict[str, Any]] = None):
    """Fabryka modeli zwracająca instancję scikit-learn compatible estimator."""
    params = params or {}
    name = name.lower()

    if name in ["logreg", "logistic", "logisticregression"]:
        return LogisticRegression(**{**{"max_iter": 2000, "class_weight": "balanced"}, **params})

    if name in ["rf", "randomforest"]:
        return RandomForestClassifier(**{**{"n_estimators": 200, "n_jobs": -1}, **params})

    if name in ["svm", "svc"]:
        return SVC(**{**{"probability": True, "kernel": "rbf"}, **params})

    if name in ["xgb", "xgboost"]:
        return XGBClassifier(**{**{"n_estimators": 300, "use_label_encoder": False, "eval_metric": "logloss"}, **params})

    if name in ["lgbm", "lightgbm"]:
        return LGBMClassifier(**{**{"n_estimators": 300, "n_jobs": -1, "verbose": -1}, **params})

    if name in ["mlp", "mlp_sk"]:
        return MLPClassifier(**{**{"max_iter": 500}, **params})

    if name in ["mlp_tf", "keras_mlp"]:
        if not _HAS_TF:
            raise RuntimeError("TensorFlow not installed.")
        return KerasMLP(**params)

    if name in ["mlp_pt", "torch_mlp"]:
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch not installed.")
        return TorchMLP(**params)

    raise ValueError(f"Unknown model: {name}")