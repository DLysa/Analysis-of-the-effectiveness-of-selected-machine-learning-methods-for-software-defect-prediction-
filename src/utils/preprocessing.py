import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression


def preprocess_features(X: pd.DataFrame) -> pd.DataFrame:

    drop_cols = [
        "lOCode",
        "branchCount",
        "b",
        "total_Op",
        "total_Opnd",
        "lOBlank",
        "lOComment"
    ]

    keep_cols = [c for c in X.columns if c not in drop_cols]
    return X[keep_cols].copy()


def get_imputers(quick: bool = False):

    if quick:
        return {"median": SimpleImputer(strategy="median")}
    return {
        "median": SimpleImputer(strategy="median"),
        "mean": SimpleImputer(strategy="mean")
    }

def get_feature_selectors():
    return {
        "none": None,
        "kbest_10": SelectKBest(score_func=f_classif, k=10),
        "rfe_logreg": RFE(
            estimator=LogisticRegression(max_iter=500),
            n_features_to_select=10,
            step=1
        )
    }
