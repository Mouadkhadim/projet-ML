"""Wrapper autour de l'implémentation officielle de TabDDPM (Kotelnikov et al., 2023).

Le cœur du modèle (diffusion gaussienne + multinomiale, débruiteur MLP) est le
code original de yandex-research/tab-ddpm, copié dans third_party/tab_ddpm
(licence MIT). Ce fichier ne fait que :
  1. transformer les données (quantile -> loi normale pour le numérique,
     codage ordinal pour le catégoriel), comme dans l'article ;
  2. entraîner le modèle conditionné sur la classe y ;
  3. générer des lignes d'une classe donnée et revenir à l'échelle d'origine.

Usage :
    gen = TabDDPMGenerator(steps=5000).fit(X_train, y_train)
    X_synth = gen.sample(n=1000, label=1)   # 1000 clients "défaut" synthétiques
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer

from src import config as C

sys.path.insert(0, str(C.ROOT / "third_party"))
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion  # noqa: E402


class ClippedDiffusion(GaussianMultinomialDiffusion):
    """Ajoute le « clipping » de x0 prédit pendant la génération.

    Le code original accepte un argument clip_denoised mais ne l'applique pas.
    Sans lui, quand le débruiteur est entraîné avec peu d'itérations (CPU),
    les premières étapes de génération divergent et les valeurs explosent.
    Comme les variables numériques sont transformées vers une loi normale
    (bornée à environ ±5.2 par le QuantileTransformer), on borne x0 prédit à
    cet intervalle : c'est l'équivalent tabulaire du clipping à [-1, 1]
    utilisé pour les images (Ho et al., 2020).
    """

    clip_value = 5.3

    def gaussian_p_mean_variance(self, model_output, x, t, clip_denoised=False,
                                 denoised_fn=None, model_kwargs=None):
        out = super().gaussian_p_mean_variance(model_output, x, t)
        x0 = out["pred_xstart"].clamp(-self.clip_value, self.clip_value)
        out["mean"], _, _ = self.gaussian_q_posterior_mean_variance(x_start=x0, x_t=x, t=t)
        out["pred_xstart"] = x0
        return out


class TabDDPMGenerator:
    def __init__(
        self,
        num_cols=C.NUM_COLS,
        cat_cols=C.CAT_COLS,
        d_layers=(256, 1024),     # config "ddpm_mlp_best" de l'article pour ce dataset
        num_timesteps=1000,
        steps=5000,               # l'article : 30 000 sur GPU ; réduit pour CPU
        batch_size=1024,
        lr=1e-3,
        weight_decay=1e-5,
        seed=C.SEED,
        verbose=True,
    ):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.d_layers = list(d_layers)
        self.num_timesteps, self.steps = num_timesteps, steps
        self.batch_size, self.lr, self.weight_decay = batch_size, lr, weight_decay
        self.seed, self.verbose = seed, verbose
        self.loss_history = []

    # ---------- transformations ----------
    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        x_num = self.qt.transform(X[self.num_cols].to_numpy(dtype=float))
        x_cat = self.oe.transform(X[self.cat_cols])
        return np.concatenate([x_num, x_cat], axis=1).astype(np.float32)

    def _decode(self, Z: np.ndarray) -> pd.DataFrame:
        n_num = len(self.num_cols)
        x_num = self.qt.inverse_transform(Z[:, :n_num])
        x_cat = self.oe.inverse_transform(Z[:, n_num:].astype(int))
        df = pd.DataFrame(x_num, columns=self.num_cols)
        # Toutes les variables numériques de ce dataset sont entières
        for c in self.num_cols:
            v = np.clip(np.round(df[c].to_numpy()), self.num_min[c], self.num_max[c])
            if c in self.grids:
                g = self.grids[c]
                i = np.clip(np.searchsorted(g, v), 1, len(g) - 1)
                v = np.where(np.abs(v - g[i - 1]) <= np.abs(v - g[i]), g[i - 1], g[i])
            df[c] = v.astype(int)
        for i, c in enumerate(self.cat_cols):
            df[c] = x_cat[:, i].astype(self.cat_dtypes[c])
        return df

    # ---------- entraînement ----------
    def fit(self, X: pd.DataFrame, y: pd.Series):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.num_min = X[self.num_cols].min()
        self.num_max = X[self.num_cols].max()
        self.cat_dtypes = X[self.cat_cols].dtypes
        # Variables à peu de valeurs distinctes (PAY_x, AGE, LIMIT_BAL par paliers) :
        # on recalera les valeurs générées sur la valeur observée la plus proche
        self.grids = {c: np.sort(X[c].unique()) for c in self.num_cols if X[c].nunique() <= 100}
        self.qt = QuantileTransformer(
            output_distribution="normal", n_quantiles=min(1000, len(X)),
            subsample=1_000_000_000, random_state=self.seed,
        ).fit(X[self.num_cols].to_numpy(dtype=float))
        self.oe = OrdinalEncoder().fit(X[self.cat_cols])

        data = torch.from_numpy(self._encode(X))
        labels = torch.from_numpy(y.to_numpy().astype(np.int64))
        self.K = np.array([len(c) for c in self.oe.categories_])
        d_in = int(self.K.sum() + len(self.num_cols))

        model = MLPDiffusion(
            d_in=d_in, num_classes=2, is_y_cond=True,
            rtdl_params={"d_layers": self.d_layers, "dropout": 0.0},
        )
        self.diffusion = ClippedDiffusion(
            num_classes=self.K, num_numerical_features=len(self.num_cols),
            denoise_fn=model, num_timesteps=self.num_timesteps,
            gaussian_loss_type="mse", scheduler="cosine",
        )
        self.diffusion.train()
        opt = torch.optim.AdamW(self.diffusion.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        n, t0 = len(data), time.time()
        bs = min(self.batch_size, n)
        for step in range(self.steps):
            idx = torch.randint(0, n, (bs,))
            loss_multi, loss_gauss = self.diffusion.mixed_loss(data[idx], {"y": labels[idx]})
            loss = loss_multi + loss_gauss
            opt.zero_grad()
            loss.backward()
            opt.step()
            for g in opt.param_groups:                     # décroissance linéaire du lr
                g["lr"] = self.lr * (1 - (step + 1) / self.steps)
            if (step + 1) % 100 == 0:
                self.loss_history.append(
                    {"step": step + 1, "loss_cat": loss_multi.item(), "loss_num": loss_gauss.item()}
                )
            if self.verbose and (step + 1) % 1000 == 0:
                print(f"  TabDDPM step {step + 1}/{self.steps} "
                      f"loss={loss.item():.4f} ({time.time() - t0:.0f}s)")
        self.diffusion.eval()
        return self

    # ---------- génération ----------
    @torch.no_grad()
    def sample(self, n: int, label: int = 1, batch_size: int = 4096) -> pd.DataFrame:
        torch.manual_seed(self.seed)
        y_dist = torch.zeros(2)
        y_dist[label] = 1.0
        parts, done = [], 0
        while done < n:
            b = min(batch_size, n - done)
            z, _ = self.diffusion.sample(b, y_dist)
            z = z.numpy()
            z = z[~np.isnan(z).any(axis=1)]
            parts.append(z)
            done += len(z)
        return self._decode(np.concatenate(parts)[:n])
