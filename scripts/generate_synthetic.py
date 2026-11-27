"""Entraîne TabDDPM sur chaque train (seed x niveau de déséquilibre) et génère
les clients "défaut" synthétiques nécessaires pour équilibrer les classes.

Les données générées sont mises en cache dans data/processed/synth/ :
run_experiments.py les relit sans réentraîner.

Usage : python -m scripts.generate_synthetic [--data chemin] [--seeds 3] [--steps 5000] [--mode cond|minority]
"""
import argparse
import time
import warnings

import pandas as pd

from src import config as C
from src.data import clean, load_raw, make_imbalanced, split
from src.tabddpm import TabDDPMGenerator

warnings.filterwarnings("ignore")
SYNTH_DIR = C.DATA_PROCESSED / "synth"


def synth_path(seed, level, mode="cond"):
    """mode="cond" : TabDDPM entraîné sur tout le train, conditionné sur la classe
    (comme dans l'article). mode="minority" : entraîné sur les seuls défauts."""
    tag = "natural" if level is None else f"{int(level * 100)}"
    prefix = "tabddpm" if mode == "cond" else "tabddpm_min"
    return SYNTH_DIR / f"{prefix}_seed{seed}_rate{tag}.csv"


def main(path, n_seeds, steps, mode="cond", force=False):
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw(path))
    feats = C.NUM_COLS + C.CAT_COLS
    for seed in range(C.SEED, C.SEED + n_seeds):
        train, _, _ = split(df, seed=seed)
        for level in C.IMBALANCE_LEVELS:
            out = synth_path(seed, level, mode)
            if out.exists() and not force:
                print(f"[cache] {out.name}")
                continue
            tr = make_imbalanced(train, level, seed=seed)
            n_pos, n_neg = int(tr[C.TARGET].sum()), int((tr[C.TARGET] == 0).sum())
            n_needed = n_neg - n_pos
            print(f"seed={seed} taux={tr[C.TARGET].mean():.3f} : {n_pos} défauts réels, "
                  f"{n_needed} à générer")
            t0 = time.time()
            fit_on = tr if mode == "cond" else tr[tr[C.TARGET] == 1]
            gen = TabDDPMGenerator(num_cols=C.DIFF_NUM_COLS, cat_cols=C.DIFF_CAT_COLS,
                                   steps=steps, seed=seed).fit(fit_on[feats], fit_on[C.TARGET])
            synth = gen.sample(n_needed, label=1)[feats]
            synth.to_csv(out, index=False)
            pd.DataFrame(gen.loss_history).to_csv(out.with_suffix(".loss.csv"), index=False)
            print(f"  -> {out.name} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(C.RAW_FILE))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--mode", choices=["cond", "minority"], default="cond",
                   help="cond : conditionné sur la classe (article) ; minority : défauts seuls")
    p.add_argument("--force", action="store_true", help="régénère même si le cache existe")
    a = p.parse_args()
    main(a.data, a.seeds, a.steps, a.mode, a.force)
