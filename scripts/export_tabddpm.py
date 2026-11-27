"""Exporte les splits (pour chaque niveau de déséquilibre) au format TabDDPM.

Usage : python -m scripts.export_tabddpm [--data chemin]
Sortie : data/processed/tabddpm/credit_<taux>/
"""
import argparse

from src import config as C
from src.data import clean, export_tabddpm, load_raw, make_imbalanced, split


def main(path):
    train, val, test = split(clean(load_raw(path)))
    for level in C.IMBALANCE_LEVELS:
        tr = make_imbalanced(train, level)
        name = f"credit_{'natural' if level is None else int(level * 100)}"
        out = export_tabddpm(tr, val, test, C.DATA_PROCESSED / "tabddpm", name)
        print(f"{name}: {len(tr)} lignes train, taux défaut {tr[C.TARGET].mean():.3f} -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    main(p.parse_args().data)
