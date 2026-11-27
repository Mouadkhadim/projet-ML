"""Chargement, nettoyage, split et création des niveaux de déséquilibre."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


def load_raw(path: Path = C.RAW_FILE) -> pd.DataFrame:
    """Lit le fichier UCI (xls, en-tête sur la 2e ligne) ou un csv équivalent."""
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, header=1)
    df = df.rename(columns={"default payment next month": C.TARGET})
    if "ID" in df.columns:
        df = df.drop(columns="ID")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage déterministe (sans statistiques apprises -> pas de fuite).

    - EDUCATION : codes 0, 5, 6 non documentés -> 4 ("autres")
    - MARRIAGE  : code 0 non documenté -> 3 ("autres")
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    df = df.drop_duplicates()
    return df


def split(df: pd.DataFrame, seed: int = C.SEED):
    """Split stratifié train / val / test AVANT tout prétraitement appris."""
    train_val, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=seed
    )
    val_ratio = C.VAL_SIZE / (1 - C.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_ratio, stratify=train_val[C.TARGET], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_imbalanced(train: pd.DataFrame, target_rate, seed: int = C.SEED) -> pd.DataFrame:
    """Sous-échantillonne la classe minoritaire du TRAIN pour atteindre `target_rate`.

    Val et test gardent la distribution naturelle : on évalue toujours dans
    les conditions réelles.
    """
    if target_rate is None:
        return train
    pos = train[train[C.TARGET] == 1]
    neg = train[train[C.TARGET] == 0]
    n_pos = int(round(target_rate * len(neg) / (1 - target_rate)))
    if n_pos > len(pos):
        raise ValueError(f"Taux {target_rate} impossible : pas assez de positifs.")
    pos_sub = pos.sample(n=n_pos, random_state=seed)
    return pd.concat([neg, pos_sub]).sample(frac=1, random_state=seed).reset_index(drop=True)


def export_tabddpm(train, val, test, out_dir: Path, name: str = "credit"):
    """Exporte au format attendu par yandex-research/tab-ddpm.

    Fichiers : X_num_{split}.npy, X_cat_{split}.npy, y_{split}.npy, info.json
    """
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    for split_name, d in [("train", train), ("val", val), ("test", test)]:
        np.save(out / f"X_num_{split_name}.npy", d[C.NUM_COLS].to_numpy(dtype=np.float32))
        np.save(out / f"X_cat_{split_name}.npy", d[C.CAT_COLS].astype(str).to_numpy())
        np.save(out / f"y_{split_name}.npy", d[C.TARGET].to_numpy(dtype=np.int64))
    info = {
        "name": name,
        "id": f"{name}--id",
        "task_type": "binclass",
        "n_num_features": len(C.NUM_COLS),
        "n_cat_features": len(C.CAT_COLS),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return out
