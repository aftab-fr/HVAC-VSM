"""Time-series foundation models as in-context virtual sensors (protocol v2).

Every backend implements  predict(ctx_y, ctx_cov, fut_covs) -> (point list, (q_lo, q_hi) dict or None)
  ctx_y   : HVAC load over the calibration set (n_ctx,)
  ctx_cov : covariates over the calibration set (n_cov, n_ctx)
  fut_covs: list of covariate blocks for the target weeks, each (n_cov, 168)
The calibration blocks are concatenated in time order. All weights are frozen except for the LoRA variant.
"""
from __future__ import annotations

import numpy as np

import covlib as cl
import vsm

WEEK = 168
COV_NAMES = ["total", "t_out", "occ", "workday", "sin_h", "cos_h"]
PHYS_NAMES = ["hphys", "hphys_occ", "excess", "excess_pos_occ", "occ", "workday", "sin_h", "cos_h"]


def covariates(b, frame, kind="raw"):
    return (vsm.raw_cov_features(frame) if kind == "raw" else vsm.phys_features(frame, b.sig)).T.astype(np.float32)


class Chronos2:
    name = "Chronos-2"

    def __init__(self, model="amazon/chronos-2", levels=(0.05, 0.1, 0.5, 0.9, 0.95)):
        import torch
        from chronos import Chronos2Pipeline
        torch.set_num_threads(int(__import__("os").environ.get("NTHREADS", "4")))
        self.pipe = Chronos2Pipeline.from_pretrained(model, device_map="cpu")
        self.levels = list(levels)

    def _inputs(self, ctx_y, ctx_cov, fut_covs):
        names = [f"c{i}" for i in range(ctx_cov.shape[0])]
        return [{"target": ctx_y.astype(np.float32),
                 "past_covariates": {n: ctx_cov[i] for i, n in enumerate(names)},
                 "future_covariates": {n: f[i] for i, n in enumerate(names)}} for f in fut_covs]

    def predict(self, ctx_y, ctx_cov, fut_covs, pipe=None):
        pipe = pipe or self.pipe
        q, mean = pipe.predict_quantiles(self._inputs(ctx_y, ctx_cov, fut_covs), prediction_length=WEEK,
                                         quantile_levels=self.levels, batch_size=64)
        q = [np.asarray(x)[0] for x in q]  # (WEEK, n_levels)
        point = [x[:, self.levels.index(0.5)] for x in q]
        quant = {lv: [x[:, i] for x in q] for i, lv in enumerate(self.levels)}
        return point, quant

    def finetune(self, ctx_y, ctx_cov, steps=150, lr=1e-4):
        """LoRA adaptation on the calibration set; the last calibration week is the validation window."""
        names = [f"c{i}" for i in range(ctx_cov.shape[0])]
        tr = {"target": ctx_y[:-WEEK].astype(np.float32),
              "past_covariates": {n: ctx_cov[i, :-WEEK] for i, n in enumerate(names)},
              "future_covariates": {n: None for n in names}}
        va = {"target": ctx_y.astype(np.float32),
              "past_covariates": {n: ctx_cov[i] for i, n in enumerate(names)},
              "future_covariates": {n: None for n in names}}
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            return self.pipe.fit([tr], prediction_length=WEEK, validation_inputs=[va], finetune_mode="lora",
                                 learning_rate=lr, num_steps=steps, batch_size=16, output_dir=tmp,
                                 min_past=min(WEEK, len(ctx_y) - 2 * WEEK) if len(ctx_y) > 3 * WEEK else WEEK // 2,
                                 remove_printer_callback=True)


class TimesFM3:
    name = "TimesFM-3.0"

    def __init__(self):
        self.be = vsm.TimesFM3Backend()

    def predict(self, ctx_y, ctx_cov, fut_covs):
        return self.be.forecast_many(np.asarray(ctx_y, np.float32), WEEK, ctx_cov, fut_covs), None


class TimesFM25Residual:
    """Univariate TimesFM 2.5 on the residual of physics + calibration (one forecast per campaign)."""
    name = "TimesFM-2.5"

    def __init__(self):
        self.be = vsm.TimesFM25Backend()


def run_campaign(model, b, weeks, kind="raw", pipe=None):
    """Estimate over Y2 (52 weekly chunks) with the calibration weeks as context."""
    C = b.calib(weeks)
    ctx_y = C["hvac"].to_numpy().astype(np.float32)
    ctx_cov = covariates(b, C, kind)
    cov2 = covariates(b, b.y2, kind)
    futs = week_chunks(cov2)
    if pipe is not None:
        point, quant = model.predict(ctx_y, ctx_cov, futs, pipe=pipe)
    else:
        point, quant = model.predict(ctx_y, ctx_cov, futs)
    est = np.concatenate(point)[:len(b.y2)]
    q = None if quant is None else {lv: np.concatenate(v)[:len(b.y2)] for lv, v in quant.items()}
    return est, q


def week_chunks(cov):
    """Split covariates (n_cov, n) into weekly blocks; the last block is padded by repeating its last hour."""
    out = []
    for s in range(0, cov.shape[1], WEEK):
        c = cov[:, s:s + WEEK]
        if c.shape[1] < WEEK:
            c = np.concatenate([c, np.repeat(c[:, -1:], WEEK - c.shape[1], axis=1)], axis=1)
        out.append(np.ascontiguousarray(c))
    return out


def loo_week_predictor(model, b, kind="raw", pipe=None):
    """fit_predict(C_train, frame) for conformal: the other calibration weeks are the context."""
    def fp(Ctr, Cte):
        ctx_y = Ctr["hvac"].to_numpy().astype(np.float32)
        f = covariates(b, Cte, kind)
        futs = week_chunks(f)
        pt = model.predict(ctx_y, covariates(b, Ctr, kind), futs, **({"pipe": pipe} if pipe is not None else {}))[0]
        return np.concatenate(pt)[:len(Cte)]
    return fp
