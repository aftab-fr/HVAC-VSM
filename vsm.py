"""Few-shot virtual sub-metering of HVAC loads (physics-guided, foundation-model based).

All series are hourly pandas objects indexed by a DatetimeIndex.
Required columns: total (kW, main meter), t_out (degC).
Ground truth for calibration and evaluation: hvac (kW).
Optional low-cost sensors: zone_t (degC), rh (%).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WEEK = 168


# ----------------------------------------------------------------------------
# Calendar and thermal helpers
# ----------------------------------------------------------------------------
def cal(idx: pd.DatetimeIndex) -> dict:
    hour = np.asarray(idx.hour)
    workday = (np.asarray(idx.dayofweek) < 5).astype(float)
    occ = workday * ((hour >= 7) & (hour < 19))
    return {"hour": hour, "workday": workday, "occ": occ, "slot": hour + 24 * workday.astype(int)}


def eff_temp(t_out: pd.Series, tau_h: float = 6.0) -> np.ndarray:
    """Outdoor temperature filtered by a first-order lag (building thermal inertia)."""
    return t_out.ewm(alpha=1.0 / tau_h, adjust=False).mean().to_numpy()


def valid_mask(df: pd.DataFrame) -> np.ndarray:
    """Hours with trustworthy measurements. Frames without a 'valid' column are fully valid.

    Invalid hours keep interpolated values so that filters and model contexts stay contiguous,
    but they are never used to fit a model, to fit the guard, or to compute a metric.
    """
    return df["valid"].to_numpy(bool) if "valid" in df.columns else np.ones(len(df), bool)


def slot_onehot(slot: np.ndarray) -> np.ndarray:
    out = np.zeros((len(slot), 48))
    out[np.arange(len(slot)), slot] = 1.0
    return out


# ----------------------------------------------------------------------------
# Physics prior: energy signature of the MAIN meter (needs no sub-meter)
# ----------------------------------------------------------------------------
@dataclass
class Signature:
    tb_h: float
    tb_c: float
    profile: np.ndarray  # 48 values: non-weather load by hour x workday
    slopes: np.ndarray  # heating occ, heating unocc, cooling occ, cooling unocc

    def terms(self, df: pd.DataFrame) -> np.ndarray:
        te, c = eff_temp(df["t_out"]), cal(df.index)
        hdd, cdd = np.maximum(0, self.tb_h - te), np.maximum(0, te - self.tb_c)
        return np.column_stack([hdd * c["occ"], hdd * (1 - c["occ"]), cdd * c["occ"], cdd * (1 - c["occ"])])

    def hvac_phys(self, df: pd.DataFrame) -> np.ndarray:
        return self.terms(df) @ self.slopes

    def base_profile(self, df: pd.DataFrame) -> np.ndarray:
        return self.profile[cal(df.index)["slot"]]


def fit_signature(df: pd.DataFrame, grid_h=(12, 14, 16, 18), grid_c=(18, 20, 22, 24)) -> Signature:
    """Change-point degree-hour regression of the main meter with non-negative slopes.

    total(t) = profile[hour, workday] + slopes . degree_hours(t) + noise
    Balance points are chosen by grid search. Uses the main meter only.
    """
    v = valid_mask(df)
    P = slot_onehot(cal(df.index)["slot"])[v]
    y = df["total"].to_numpy()[v]
    lb = np.r_[np.full(48, -np.inf), np.zeros(4)]
    best = None
    for tb_h in grid_h:
        for tb_c in grid_c:
            if tb_c < tb_h:
                continue
            sig = Signature(tb_h, tb_c, np.zeros(48), np.zeros(4))
            X = np.column_stack([P, sig.terms(df)[v]])
            res = lsq_linear(X, y, bounds=(lb, np.inf))
            if best is None or res.cost < best[0]:
                best = (res.cost, Signature(tb_h, tb_c, res.x[:48], res.x[48:]))
    return best[1]


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
def est_signature_only(df, sig, **_):
    """Unsupervised: weather-dependent part of the main-meter energy signature."""
    return sig.hvac_phys(df)


def est_baseload_subtraction(df, sig, **_):
    """Unsupervised: main meter minus the mild-weather load profile."""
    te, slot = eff_temp(df["t_out"]), cal(df.index)["slot"]
    mild = (te > sig.tb_h) & (te < sig.tb_c) & valid_mask(df)
    if mild.sum() < 48 * 3:
        mild = (np.abs(te - np.median(te)) < 2) & valid_mask(df)
    ref = pd.Series(df["total"].to_numpy()[mild]).groupby(slot[mild]).median()
    base = ref.reindex(range(48)).interpolate(limit_direction="both").to_numpy()[slot]
    return np.maximum(0.0, df["total"].to_numpy() - base)


def ridge_predict(X_cal, y_cal, X_all, alpha=1.0):
    """Ridge regression fitted on the calibration rows and applied to every row.

    Features are standardised with the mean and spread of the WHOLE record, not of the calibration
    window. The features carry no labels, so this leaks nothing, and it avoids dividing by the
    near-zero spread a feature can have inside one season (cooling degree-hours in winter), which
    otherwise makes the prediction explode in the opposite season. Constant features are dropped.
    """
    mu, sd = X_all.mean(axis=0), X_all.std(axis=0)
    keep = sd > 1e-9 * (np.abs(mu) + 1.0)
    Z = lambda X: (X[:, keep] - mu[keep]) / sd[keep]
    m = Ridge(alpha=alpha).fit(Z(X_cal), y_cal)
    return m.predict(Z(X_all))


def raw_features(df, sensors):
    c = cal(df.index)
    cols = [df["total"].to_numpy(), df["t_out"].to_numpy(), c["hour"], c["workday"]]
    cols += [df[s].to_numpy() for s in sensors]
    return np.column_stack(cols)


def est_gbm(df, sig, calib, sensors=(), **_):
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0)
    v = valid_mask(calib)
    m.fit(raw_features(calib, sensors)[v], calib["hvac"].to_numpy()[v])
    return m.predict(raw_features(df, sensors))


def est_ridge(df, sig, calib, sensors=(), **_):
    v = valid_mask(calib)
    return ridge_predict(raw_features(calib, sensors)[v], calib["hvac"].to_numpy()[v], raw_features(df, sensors))


# ----------------------------------------------------------------------------
# Physics-guided features and calibrated stage
# ----------------------------------------------------------------------------
def phys_features(df, sig, sensors=()):
    c, te = cal(df.index), eff_temp(df["t_out"])
    phys = sig.hvac_phys(df)
    excess = df["total"].to_numpy() - sig.base_profile(df)  # main meter minus non-weather profile
    cols = [phys, phys * c["occ"], excess, np.maximum(excess, 0) * c["occ"], c["occ"], c["workday"],
            np.sin(2 * np.pi * c["hour"] / 24), np.cos(2 * np.pi * c["hour"] / 24)]
    if "zone_t" in sensors:  # indoor-outdoor gap drives the heat flow through the envelope
        zt = df["zone_t"].to_numpy()
        cols += [np.maximum(0, zt - te), np.maximum(0, te - zt)]
    if "rh" in sensors:
        cols += [df["rh"].to_numpy()]
    return np.column_stack(cols)


def raw_cov_features(df, sig=None, sensors=()):
    """Covariates without any physics: main meter, outdoor temperature and calendar only."""
    c = cal(df.index)
    cols = [df["total"].to_numpy(), df["t_out"].to_numpy(), c["occ"], c["workday"],
            np.sin(2 * np.pi * c["hour"] / 24), np.cos(2 * np.pi * c["hour"] / 24)]
    cols += [df[s].to_numpy() for s in sensors]
    return np.column_stack(cols)


def est_physcal(df, sig, calib, sensors=(), **_):
    """Physics prior rescaled and corrected on the short calibration window (no foundation model)."""
    v = valid_mask(calib)
    return ridge_predict(phys_features(calib, sig, sensors)[v], calib["hvac"].to_numpy()[v], phys_features(df, sig, sensors))


# ----------------------------------------------------------------------------
# Physics guard (output projection)
# ----------------------------------------------------------------------------
@dataclass
class Guard:
    base_min: np.ndarray  # lower bound of non-HVAC load per hour x workday slot
    ratio_lo: float
    ratio_hi: float

    def apply(self, est, df, sig):
        slot = cal(df.index)["slot"]
        upper = np.maximum(df["total"].to_numpy() - self.base_min[slot], 0.0)
        y = np.clip(est, 0.0, upper)  # 0 <= HVAC <= main meter - minimum base load
        day = np.asarray(df.index.normalize())
        phys = sig.hvac_phys(df)
        e_est = pd.Series(y).groupby(day).transform("sum").to_numpy()
        e_phy = pd.Series(phys).groupby(day).transform("sum").to_numpy()
        ok = e_phy > 0.05 * np.nanmax(e_phy)  # only constrain days with a clear weather-driven load
        lo, hi = self.ratio_lo * e_phy, self.ratio_hi * e_phy
        scale = np.ones_like(y)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(ok & (e_est > hi), hi / e_est, scale)
            scale = np.where(ok & (e_est < lo) & (e_est > 0), lo / e_est, scale)
        return np.clip(y * scale, 0.0, upper)


def fit_guard(calib, sig, widen=1.5) -> Guard:
    v = valid_mask(calib)
    slot = cal(calib.index)["slot"]
    base = (calib["total"] - calib["hvac"]).to_numpy()
    bmin = pd.Series(base[v]).groupby(slot[v]).quantile(0.05).reindex(range(48))
    bmin = bmin.interpolate(limit_direction="both").to_numpy()
    day = np.asarray(calib.index.normalize())
    e_true = pd.Series(calib["hvac"].to_numpy()).groupby(day).sum()
    e_phy = pd.Series(sig.hvac_phys(calib)).groupby(day).sum()
    full_day = pd.Series(v).groupby(day).mean() > 0.95  # ignore days with missing hours
    keep = (e_phy > 0.05 * max(e_phy.max(), 1e-9)) & full_day
    if keep.sum() >= 3:
        r = (e_true[keep] / e_phy[keep]).to_numpy()
        lo, hi = np.quantile(r, 0.05) / widen, np.quantile(r, 0.95) * widen
    else:  # calibration in a mild period: daily-energy constraint is uninformative
        lo, hi = 0.0, np.inf
    return Guard(bmin, lo, hi)


# ----------------------------------------------------------------------------
# Forecasting backends: TimesFM adapters and a stand-in for pipeline tests
# ----------------------------------------------------------------------------
class StandInBackend:
    """NOT TimesFM. In-context ridge on covariates plus an hour-of-week residual profile.

    It exists only so the pipeline can be tested without PyTorch. Never report its numbers
    as foundation-model results.
    """
    name = "stand-in (not TimesFM)"

    def forecast(self, context, horizon, cov_ctx=None, cov_future=None, phase=0):
        resid, pred = context.copy(), np.zeros(horizon)
        if cov_ctx is not None:
            m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(cov_ctx.T, context)
            resid, pred = context - m.predict(cov_ctx.T), m.predict(cov_future.T)
        how_ctx = (phase + np.arange(len(context))) % WEEK
        prof = pd.Series(resid).groupby(how_ctx).mean().reindex(range(WEEK)).fillna(0.0).to_numpy()
        return pred + prof[(phase + len(context) + np.arange(horizon)) % WEEK]


class TimesFM25Backend:
    """TimesFM 2.5 (Apache-2.0 weights). Univariate: forecasts the residual of the physics stage."""
    name = "TimesFM-2.5"
    uses_covariates = False

    def __init__(self, max_context=2048, max_horizon=WEEK):
        import timesfm
        self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        self.m.compile(timesfm.ForecastConfig(max_context=max_context, max_horizon=max_horizon,
                                              normalize_inputs=True, use_continuous_quantile_head=True))
        self._cache = {}

    def forecast(self, context, horizon, cov_ctx=None, cov_future=None, phase=0):
        # Univariate: the forecast depends only on the context, so identical contexts are cached.
        # In anchored mode every weekly chunk shares the calibration context, hence one model call.
        ctx = np.asarray(context, dtype=np.float32)
        key = (ctx.tobytes(), int(horizon))
        if key not in self._cache:
            point, _ = self.m.forecast(horizon=WEEK, inputs=[ctx])
            self._cache[key] = np.asarray(point)[0]
        return self._cache[key][:horizon]


class TimesFM3Backend:
    """TimesFM 3.0 (non-commercial weights, research use). Conditions on past-and-future covariates:
    the model sees the covariates over the calibration window and over the target week, plus the
    sub-metered load over the calibration window, and outputs the load for the target week."""
    name = "TimesFM-3.0"
    uses_covariates = True

    def __init__(self, batch=8):
        import timesfm
        self.m = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
        self.batch, self._cache, self._batch_ok, self.calls = batch, {}, True, 0

    @staticmethod
    def _vec(out, horizon):
        f = getattr(out, "forecast", out)
        return np.asarray(f, dtype=float).reshape(-1)[:horizon]

    def forecast(self, context, horizon, cov_ctx=None, cov_future=None, phase=0):
        return self.forecast_many(context, horizon, cov_ctx, None if cov_ctx is None else [cov_future])[0]

    def forecast_many(self, context, horizon, cov_ctx, cov_futures):
        """One forecast per future-covariate block, all from the same context. Results are cached,
        so variants that differ only after the model call (guard on or off) cost nothing extra."""
        ctx = np.ascontiguousarray(context, dtype=np.float32)
        if cov_ctx is None:
            return [self._vec(self.m.predict(ctx, horizon=horizon), horizon)]
        cc = np.ascontiguousarray(cov_ctx, dtype=np.float32)
        base = (ctx.tobytes(), cc.tobytes(), int(horizon))
        covs = [np.ascontiguousarray(np.concatenate([cc, cf], axis=1), dtype=np.float32) for cf in cov_futures]
        keys = [base + (c[:, cc.shape[1]:].tobytes(),) for c in covs]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        for j in range(0, len(todo), self.batch):
            part = todo[j:j + self.batch]
            outs = None
            if self._batch_ok and len(part) > 1:
                try:
                    outs = list(self.m.predict_batch([ctx] * len(part), horizon=horizon,
                                                     past_future_covariates=[covs[i] for i in part]))
                    assert len(outs) == len(part)
                except Exception as e:  # fall back to one call per series
                    print("predict_batch unavailable, using single calls:", repr(e)[:200], flush=True)
                    self._batch_ok, outs = False, None
            if outs is None:
                outs = [self.m.predict(ctx, horizon=horizon, past_future_covariates=covs[i]) for i in part]
            for i, o in zip(part, outs):
                self._cache[keys[i]] = self._vec(o, horizon)
            self.calls += len(part)
        return [self._cache[k] for k in keys]


StandInBackend.uses_covariates = True


def make_backend(name: str):
    return {"standin": StandInBackend, "timesfm25": TimesFM25Backend, "timesfm3": TimesFM3Backend}[name]()


# ----------------------------------------------------------------------------
# Proposed method: calibrate once, meter virtually
# ----------------------------------------------------------------------------
def est_fm(df, sig, calib, sensors=(), backend=None, guard=True, context_mode="anchored", cov="phys", **_):
    """Foundation-model virtual meter.

    Context  = sub-metered HVAC load of the calibration window (the only labels ever used).
    Covariates = physics-guided features, known for both the context and the target period.
    The target period is processed in one-week chunks.
      anchored: every chunk is forecast directly from the calibration window (no error feedback).
      rolling : the context slides forward and is extended with the model's own guarded estimates.
    A backend without covariate support forecasts the residual of the calibrated physics stage.
    """
    backend = backend or StandInBackend()
    use_cov = getattr(backend, "uses_covariates", False)
    y_ctx0 = calib["hvac"].to_numpy().astype(float)
    feats = phys_features if cov == "phys" else raw_cov_features  # "raw": no physics in the inputs
    cov_ctx0 = feats(calib, sig, sensors).T
    cov_all = feats(df, sig, sensors).T
    base_all = est_physcal(df, sig, calib, sensors)
    if not use_cov:
        y_ctx0 = y_ctx0 - est_physcal(calib, sig, calib, sensors)
    g = fit_guard(calib, sig) if guard else None
    n, out = len(df), np.zeros(len(df))
    y_ctx, cov_ctx = y_ctx0.copy(), cov_ctx0.copy()
    pre = {}
    if use_cov and context_mode == "anchored" and hasattr(backend, "forecast_many"):
        full = [s for s in range(0, n, WEEK) if s + WEEK <= n]  # all full weeks share one context
        res = backend.forecast_many(y_ctx0, WEEK, cov_ctx0, [cov_all[:, s:s + WEEK] for s in full])
        pre = dict(zip(full, res))
    for s in range(0, n, WEEK):
        e = min(s + WEEK, n)
        ph_t = int(df.index[s].weekday() * 24 + df.index[s].hour)
        phase = (ph_t - len(y_ctx)) % WEEK  # the context always ends where the chunk starts
        f = pre[s] if s in pre else backend.forecast(y_ctx, e - s, cov_ctx if use_cov else None,
                                                     cov_all[:, s:e] if use_cov else None, phase=phase)
        est = f if use_cov else base_all[s:e] + f
        if g is not None:
            est = g.apply(est, df.iloc[s:e], sig)
        out[s:e] = est
        if context_mode == "rolling":
            fed = est if use_cov else est - base_all[s:e]
            y_ctx = np.r_[y_ctx, fed][-len(y_ctx0) - 4 * WEEK:]
            cov_ctx = np.c_[cov_ctx, cov_all[:, s:e]][:, -len(y_ctx):]
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def metrics(y, yhat, idx, mask=None) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if mask is not None:
        mask = np.asarray(mask, bool)
        y, yhat, idx = y[mask], yhat[mask], idx[mask]
    month = np.asarray(idx.to_period("M").astype(str))
    em, eh = pd.Series(y).groupby(month).sum(), pd.Series(yhat).groupby(month).sum()
    return {
        "NMAE": np.abs(yhat - y).sum() / max(y.sum(), 1e-9),
        "CVRMSE": np.sqrt(np.mean((yhat - y) ** 2)) / max(y.mean(), 1e-9),
        "EnergyErr_%": 100 * (yhat.sum() - y.sum()) / max(y.sum(), 1e-9),
        "MonthlyAbsErr_%": 100 * (eh - em).abs().sum() / max(em.sum(), 1e-9),
    }


# ----------------------------------------------------------------------------
# Data: generic CSV loader and a simulated building for pipeline tests
# ----------------------------------------------------------------------------
def load_building(spec: dict) -> pd.DataFrame:
    """Load one building from CSV files into an hourly frame.

    spec = {"name": ..., "series": {"total": {...}, "hvac": {...}, "t_out": {...}, "zone_t": {...}}}
    each series: {"path", "time_col", "value_col", "sep" (","), "agg" ("mean"|"sum"), "scale" (1.0),
                  "add": [more value specs to sum, e.g. several HVAC sub-meters]}
    Use agg="sum" for kWh-per-interval meters: hourly kWh equals mean kW over the hour.
    """
    out = {}
    for key, s in spec["series"].items():
        parts = []
        for p in [s] + s.get("add", []):
            p = {**s, **p}
            raw = pd.read_csv(p["path"], sep=p.get("sep", ","))
            ser = pd.Series(pd.to_numeric(raw[p["value_col"]], errors="coerce").to_numpy(),
                            index=pd.to_datetime(raw[p["time_col"]], errors="coerce")).dropna()
            ser = ser[~ser.index.duplicated()].sort_index()
            ser = ser.resample("1h").sum(min_count=1) if p.get("agg", "mean") == "sum" else ser.resample("1h").mean()
            parts.append(ser * p.get("scale", 1.0))
        out[key] = sum(parts)
    df = pd.DataFrame(out)
    df = df.interpolate(limit=3).dropna(subset=["total", "hvac", "t_out"])
    df.attrs["name"] = spec["name"]
    return df


def simulate_building(seed=0, start="2017-01-01", days=730) -> pd.DataFrame:
    """Simulated office building. For testing the code path only, not for reported results."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=24 * days, freq="h")
    c, doy = cal(idx), np.asarray(idx.dayofyear)
    ar = np.zeros(len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.97 * ar[i - 1] + rng.normal(0, 0.6)
    t_out = 11 + 9 * np.sin(2 * np.pi * (doy - 110) / 365) + 4 * np.sin(2 * np.pi * (c["hour"] - 9) / 24) + ar
    closed = ((doy > 215) & (doy < 230)) | (doy > 357)
    occ = c["occ"] * np.where(closed, 0.15, 1.0)
    occ_s = pd.Series(occ).rolling(2, min_periods=1).mean().to_numpy()
    dark = ((c["hour"] < 8) | (c["hour"] > 17)).astype(float)
    base = (18 + rng.uniform(30, 55) * occ_s + 6 * dark * occ_s) * (1 + rng.normal(0, 0.06, len(idx)))
    te = eff_temp(pd.Series(t_out), tau_h=rng.uniform(4, 9))
    sp_h, sp_c = np.where(occ > 0.5, 20.5, 16.0), np.where(occ > 0.5, 25.0, 29.0)
    gains = 3.0 * occ_s
    boost = np.where((c["workday"] > 0) & (c["hour"] >= 5) & (c["hour"] < 8), 1.6, 1.0)
    sp_h = np.where((c["workday"] > 0) & (c["hour"] >= 5) & (c["hour"] < 7), 20.5, sp_h)
    heat = rng.uniform(3.0, 5.0) * np.maximum(0, sp_h - te - gains) * boost
    cool = rng.uniform(4.0, 7.0) * np.maximum(0, te + gains - sp_c)
    hvac = (heat / 2.8 + cool / 3.2 + 7.0 * occ_s) * (1 + rng.normal(0, 0.08, len(idx)))
    zone_t = np.where(occ > 0.5, 21.5, np.clip(0.6 * te + 0.4 * 21, 15, 28)) + rng.normal(0, 0.3, len(idx))
    rh = np.clip(55 - 0.8 * (t_out - 11) + rng.normal(0, 5, len(idx)), 20, 90)
    df = pd.DataFrame({"total": base + hvac, "hvac": hvac, "t_out": t_out, "zone_t": zone_t, "rh": rh}, index=idx)
    df.attrs["name"] = f"sim-{seed}"
    return df
