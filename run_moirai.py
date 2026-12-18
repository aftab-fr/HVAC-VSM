"""Moirai 1.1 (small) as an in-context virtual sensor. Runs in .venv_moirai (uni2ts pins its own torch).

  .venv_moirai/Scripts/python.exe run_moirai.py --out results_cov
Same campaigns, covariates and row format as run_cov.py --model chronos2.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import covlib as cl
import vsm
from run_cov import COHORTS, base_row, tsfm_designs

WEEK = 168
LEVELS = (0.05, 0.1, 0.5, 0.9, 0.95)


class Moirai:
    def __init__(self, size="small"):
        from uni2ts.model.moirai import MoiraiModule
        torch.set_num_threads(int(__import__("os").environ.get("NTHREADS", "4")))
        self.module = MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-{size}")
        self._m = {}

    def _model(self, ctx_len, n_cov):
        from uni2ts.model.moirai import MoiraiForecast
        k = (ctx_len, n_cov)
        if k not in self._m:
            self._m[k] = MoiraiForecast(module=self.module, prediction_length=WEEK, context_length=ctx_len,
                                        patch_size=32, num_samples=100, target_dim=1,
                                        feat_dynamic_real_dim=n_cov, past_feat_dynamic_real_dim=0).eval()
        return self._m[k]

    def predict(self, ctx_y, ctx_cov, fut_covs):
        n, c = len(ctx_y), ctx_cov.shape[0]
        m = self._model(n, c)
        B = len(fut_covs)
        pt = torch.tensor(np.tile(ctx_y[None, :, None], (B, 1, 1)), dtype=torch.float32)
        feat = np.stack([np.concatenate([ctx_cov, f], axis=1).T for f in fut_covs])  # (B, n+WEEK, c)
        out = []
        with torch.no_grad():
            for s in range(0, B, 13):
                e = min(s + 13, B)
                smp = m(past_target=pt[s:e], past_observed_target=torch.ones_like(pt[s:e], dtype=torch.bool),
                        past_is_pad=torch.zeros(e - s, n, dtype=torch.bool),
                        feat_dynamic_real=torch.tensor(feat[s:e], dtype=torch.float32),
                        observed_feat_dynamic_real=torch.ones(e - s, n + WEEK, c, dtype=torch.bool))
                out.append(smp.numpy())  # (b, samples, WEEK)
        smp = np.concatenate(out).reshape(B, -1, WEEK)
        q = np.quantile(smp, LEVELS, axis=1)  # (levels, B, WEEK)
        point = [q[LEVELS.index(0.5), i] for i in range(B)]
        quant = {lv: [q[j, i] for i in range(B)] for j, lv in enumerate(LEVELS)}
        return point, quant


def covariates(frame):
    return vsm.raw_cov_features(frame).T.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_cov")
    ap.add_argument("--cohorts", default="A,B")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    model = Moirai()
    for cohort in a.cohorts.split(","):
        fr = cl.load_frames(COHORTS[cohort], only=a.only.split(",") if a.only else None)
        outdir = Path(a.out) / "moirai"
        outdir.mkdir(parents=True, exist_ok=True)
        for name, f, cs, lat, _ in fr:
            fo = outdir / f"{name}.csv"
            if fo.exists():
                continue
            b = cl.Building(f, name, cs, lat)
            t, rows = time.time(), []
            cov2 = covariates(b.y2)
            futs = cl.week_chunks(cov2)
            y, v = b.y2["hvac"].to_numpy(), b.valid[52 * WEEK:]
            for d in tsfm_designs(b):
                C = b.calib(d["weeks"])
                if vsm.valid_mask(C).mean() < 0.8:
                    continue
                cov, dist, delta = b.coverage(d["weeks"])
                br = base_row(b, cohort, d, cov, b.coverage(d["weeks"], target="y1")[0])
                point, quant = model.predict(C["hvac"].to_numpy().astype(np.float32), covariates(C), futs)
                est = np.concatenate(point)[:len(y)]
                q = {lv: np.concatenate(x)[:len(y)] for lv, x in quant.items()}
                r = br | dict(method="Moirai") | cl.metrics(b, est)
                for lv, lo, hi in ((80, 0.1, 0.9), (90, 0.05, 0.95)):
                    r[f"picp_nativeq{lv}"] = ((y >= q[lo]) & (y <= q[hi]))[v].mean()
                    r[f"width_native{lv}"] = (q[hi] - q[lo])[v].mean() / max(y[v].mean(), 1e-9)
                d2 = dist[52 * WEEK:]
                g = cl.gate(d2, delta)
                rows.append(r)
                rows.append(br | dict(method="Hybrid (Moirai + max-plus)", gate_mean=float(g[v].mean()))
                            | cl.metrics(b, g * est + (1 - g) * cl.est_maxplus(b, C)))
            pd.DataFrame(rows).to_csv(fo, index=False)
            print(f"moirai {name}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
