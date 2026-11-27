"""Prétraitement appris sur le train uniquement (scaler, one-hot)."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), C.NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), C.CAT_COLS),
        ]
    )
