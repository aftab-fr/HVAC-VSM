"""Coverage-aware calibrate-and-remove virtual sub-metering (protocol v2).

Protocol
  Y1 = the 52 weeks from the first Monday of the record (campaign year), Y2 = the next 52 weeks (test year).
  Every label-free quantity (energy signature, feature scaling, coverage features, mild-day profile) is
  fitted on Y1 main meter and weather only. HVAC labels are used only on the calibration set C, a set of
  whole weeks inside Y1. Every campaign of a building is scored on the same Y2 hours.

Contents: year split, coverage (support and load-weighted), campaign designs, label-free baselines,
few-shot regressors, max-plus virtual sensor, coverage-gated hybrid, conformal intervals, transfer.
Imports no deep-learning package, so it also runs in the Moirai environment.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

import vsm

WEEK = 168
SEASON_MONTH = {"winter": 1, "spring": 4, "summer": 7, "autumn": 10}


# ----------------------------------------------------------------------------
# Years
# ----------------------------------------------------------------------------
def year_split(df):
    """Return (t0, n_weeks_y2): t0 = first Monday 00:00 in the record; Y1 = weeks 0..51, Y2 = weeks 52..103."""
    first = df.index[0]
    t0 = first.normalize() + pd.Timedelta(days=(7 - first.normalize().weekday()) % 7)
    if t0 < first:
        t0 += pd.Timedelta(days=7)
    return t0


class Building:
    """A building frame cut into Y1 and Y2 with every label-free model fitted on Y1."""

    def __init__(self, df: pd.DataFrame, name: str, calib_starts=None, lat=None):
        self.name = name
        t0 = year_split(df)
        end = t0 + pd.Timedelta(weeks=104)
        self.df = df.loc[t0:end - pd.Timedelta(hours=1)].copy()
        n1 = 52 * WEEK
        self.y1 = self.df.iloc[:n1]
        self.y2 = self.df.iloc[n1:]
        self.t0 = t0
        self.valid = vsm.valid_mask(self.df)
        self.sig = vsm.fit_signature(self.y1)  # Y1 main meter only
        self.calib_starts = calib_starts or {}
        self.south = lat is not None and lat < 0
        self._z()

    # --- coverage features ------------------------------------------------------
    def _z(self):
        df, sig = self.df, self.sig
        te = vsm.eff_temp(df["t_out"])
        c = vsm.cal(df.index)
        how = np.asarray(df.index.dayofweek) * 24 + np.asarray(df.index.hour)
        excess = df["total"].to_numpy() - sig.base_profile(df)
        Z = np.column_stack([te, np.maximum(0, sig.tb_h - te), np.maximum(0, te - sig.tb_c),
                             np.sin(2 * np.pi * how / WEEK), np.cos(2 * np.pi * how / WEEK), c["occ"], excess])
        v1 = self.valid[:52 * WEEK]
        mu, sd = Z[:52 * WEEK][v1].mean(0), Z[:52 * WEEK][v1].std(0)
        self.Z = (Z - mu) / np.where(sd > 1e-9, sd, 1.0)
        self.hphys = sig.hvac_phys(df)
        self.w = np.maximum(self.hphys, 0.05 * max(np.mean(self.hphys[self.valid]), 1e-6))
        # D[w, t]: distance from hour t to the nearest valid hour of Y1 week w
        n = len(df)
        self.D = np.full((52, n), np.inf)
        self.Dself = np.full((52, WEEK), np.inf)  # nearest valid hour of the same week on another day
        day = np.arange(WEEK) // 24
        for w in range(52):
            sl = slice(w * WEEK, (w + 1) * WEEK)
            vw = self.valid[sl]
            if vw.sum() < 24:
                continue
            Zw = self.Z[sl][vw]
            nn = NearestNeighbors(n_neighbors=1).fit(Zw)
            self.D[w] = nn.kneighbors(self.Z, return_distance=True)[0][:, 0]
            P = np.linalg.norm(self.Z[sl][:, None, :] - self.Z[sl][None, :, :], axis=2)
            P[:, ~vw] = np.inf
            P[day[:, None] == day[None, :]] = np.inf
            self.Dself[w] = P.min(1)

    def coverage(self, weeks, target="y2"):
        """Support coverage, load-weighted coverage and aggregated kNN novelty of the calibration weeks
        over Y2 (realised) or Y1 (planning). delta_C: 95th percentile of leave-one-day-out
        nearest-neighbour distances of the calibration hours."""
        weeks = sorted(set(weeks))
        d = self.D[weeks].min(0)
        loo = []
        for w in weeks:
            others = [x for x in weeks if x != w]
            dw = self.Dself[w].copy()
            if others:
                dw = np.minimum(dw, self.D[others][:, w * WEEK:(w + 1) * WEEK].min(0))
            vw = self.valid[w * WEEK:(w + 1) * WEEK]
            loo.append(dw[vw])
        loo = np.concatenate(loo)
        delta = np.quantile(loo[np.isfinite(loo)], 0.95)
        sl = slice(52 * WEEK, None) if target == "y2" else slice(0, 52 * WEEK)
        v = self.valid[sl]
        inside = (d[sl] <= delta)[v]
        w = self.w[sl][v]
        return dict(kappa=inside.mean(), kappa_w=(w * inside).sum() / w.sum(),
                    novelty=np.mean(d[sl][v]) , delta=delta), d, delta

    # --- calibration sets -------------------------------------------------------
    def calib(self, weeks):
        idx = np.concatenate([np.arange(w * WEEK, (w + 1) * WEEK) for w in sorted(set(weeks))])
        return self.df.iloc[idx]

    def season_week(self, season):
        if season in self.calib_starts:
            t = pd.Timestamp(self.calib_starts[season])
        else:
            m = SEASON_MONTH[season]
            if self.south:
                m = {1: 7, 4: 10, 7: 1, 10: 4}[m]
            t = None
            for y in (self.t0.year, self.t0.year + 1):
                cand = pd.Timestamp(year=y, month=m, day=1)
                cand += pd.Timedelta(days=(7 - cand.weekday()) % 7)
                if cand >= self.t0:
                    t = cand
                    break
        w = int((t - self.t0).days // 7)
        return w % 52


# ----------------------------------------------------------------------------
# Campaign designs
# ----------------------------------------------------------------------------
def block(start, length):
    return [(start + i) % 52 for i in range(length)]


def designs(b: Building, L: int, n_random=10, seed=0):
    """All campaigns of budget L weeks. Returns a list of dicts (design, K, weeks, tag)."""
    out = []
    ss = {s: b.season_week(s) for s in SEASON_MONTH}
    for s, w in ss.items():  # usual practice: one block at the start of a season
        out.append(dict(design="season", K=1, tag=s, weeks=block(min(w, 52 - L), L)))
    if L >= 2:
        h = L // 2
        for a, c in (("winter", "summer"), ("spring", "autumn")):
            out.append(dict(design="two-season", K=2, tag=f"{a}+{c}",
                            weeks=block(min(ss[a], 52 - h), h) + block(min(ss[c], 52 - h), h)))
    usable = [w for w in range(52) if b.valid[w * WEEK:(w + 1) * WEEK].mean() >= 0.8]
    ok = lambda ws: all(x in usable for x in ws)
    plan = lambda ws: b.coverage(ws, target="y1")[0]["kappa_w"]
    # coverage-optimal, one block
    c1 = [block(s, L) for s in range(0, 52 - L + 1) if ok(block(s, L))]
    if c1:
        best = max(c1, key=plan)
        out.append(dict(design="coverage-optimal", K=1, tag="K1", weeks=best))
    # coverage-optimal, two blocks of L/2 weeks
    if L >= 2:
        h = L // 2
        starts = [s for s in range(0, 52 - h + 1) if ok(block(s, h))]
        c2 = [block(s1, h) + block(s2, h) for s1, s2 in itertools.combinations(starts, 2) if s2 >= s1 + h]
        if c2:
            best = max(c2, key=plan)
            out.append(dict(design="coverage-optimal", K=2, tag="K2", weeks=best))
    # visit-aligned: quarterly maintenance visits at weeks phase + 13k; best K<=2 campaign on those weeks
    for phase in range(13):
        vis = [phase + 13 * k for k in range(4)]
        cands = [block(v, L) for v in vis if v + L <= 52 and ok(block(v, L))]
        if L >= 2:
            h = L // 2
            cands += [block(v1, h) + block(v2, h) for v1, v2 in itertools.combinations(vis, 2)
                      if v2 + h <= 52 and ok(block(v1, h) + block(v2, h))]
        if cands:
            best = max(cands, key=plan)
            out.append(dict(design="visit-aligned", K=1 if len(set(best)) == L and _contig(best) else 2,
                            tag=f"phase{phase:02d}", weeks=best))
    # random campaigns (spread of coverage for RQ2)
    rng = np.random.default_rng(seed + 1000 * L)
    for k in range(n_random):
        if c1:
            out.append(dict(design="random", K=1, tag=f"r1-{k}", weeks=c1[rng.integers(len(c1))]))
        if L >= 2 and c2:
            out.append(dict(design="random", K=2, tag=f"r2-{k}", weeks=c2[rng.integers(len(c2))]))
    for o in out:
        o["L"] = L
        o["weeks"] = sorted(int(x) for x in o["weeks"])
    return out


def _contig(ws):
    ws = sorted(ws)
    return all(b - a == 1 for a, b in zip(ws, ws[1:]))


# ----------------------------------------------------------------------------
# Features (scaling fitted on Y1)
# ----------------------------------------------------------------------------
def raw_X(df, sensors=()):
    return vsm.raw_features(df, sensors)


def phys_X(df, sig, sensors=()):
    return vsm.phys_features(df, sig, sensors)


def ridge_fit_predict(Xc, yc, Xref, Xout, alpha=1.0):
    mu, sd = Xref.mean(0), Xref.std(0)
    keep = sd > 1e-9 * (np.abs(mu) + 1)
    Z = lambda X: (X[:, keep] - mu[keep]) / sd[keep]
    return Ridge(alpha=alpha).fit(Z(Xc), yc).predict(Z(Xout))


# ----------------------------------------------------------------------------
# Estimators. Each returns the estimate over Y2 (and, where asked, over any frame).
# ----------------------------------------------------------------------------
def est_signature(b, C=None):
    return b.sig.hvac_phys(b.y2)


def est_baseload(b, C=None):
    """Main meter minus the median mild-weather profile of Y1."""
    y1, sig = b.y1, b.sig
    te, slot = vsm.eff_temp(y1["t_out"]), vsm.cal(y1.index)["slot"]
    v = vsm.valid_mask(y1)
    mild = (te > sig.tb_h) & (te < sig.tb_c) & v
    if mild.sum() < 48 * 3:
        mild = (np.abs(te - np.median(te)) < 2) & v
    ref = pd.Series(y1["total"].to_numpy()[mild]).groupby(slot[mild]).median()
    base = ref.reindex(range(48)).interpolate(limit_direction="both").to_numpy()
    return np.maximum(0.0, b.y2["total"].to_numpy() - base[vsm.cal(b.y2.index)["slot"]])


def est_ridge(b, C, out=None):
    out = b.y2 if out is None else out
    v = vsm.valid_mask(C)
    return ridge_fit_predict(raw_X(C)[v], C["hvac"].to_numpy()[v], raw_X(b.y1), raw_X(out))


def est_gbm(b, C, out=None, extra=None):
    out = b.y2 if out is None else out
    v = vsm.valid_mask(C)
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0)
    m.fit(raw_X(C)[v], C["hvac"].to_numpy()[v])
    return m.predict(raw_X(out))


def est_physcal(b, C, out=None):
    out = b.y2 if out is None else out
    v = vsm.valid_mask(C)
    return ridge_fit_predict(phys_X(C, b.sig)[v], C["hvac"].to_numpy()[v], phys_X(b.y1, b.sig), phys_X(out, b.sig))


def maxplus_fit(b, C, prior_weeks=1.0):
    """Max-plus virtual sensor  H = min(P, lambda_s + gamma * Hphys),  Hphys = max(a_h (Tb_h - Te), 0, a_c (Te - Tb_c))
    per working/non-working hours (a tropical polynomial of the effective temperature taken from the Y1 signature).
    lambda_s >= 0 (48 slots) and gamma >= 0 are fitted on C by bounded least squares, with a Gaussian prior
    gamma ~ 1 worth `prior_weeks` weeks of typical weather-driven load: the signature already estimates the
    weather-driven load in the units of the main meter, so a unit gain is the label-free default and a
    calibration without weather-driven hours leaves it there (season transfer)."""
    v = vsm.valid_mask(C)
    S = vsm.slot_onehot(vsm.cal(C.index)["slot"])[v]
    x = b.sig.hvac_phys(C)[v]
    y = C["hvac"].to_numpy()[v]
    hp1 = b.sig.hvac_phys(b.y1)
    kappa = prior_weeks * WEEK * np.mean(hp1 ** 2)
    A = np.column_stack([S, x])
    rhs = y
    if kappa > 0:
        A = np.vstack([A, np.r_[np.zeros(48), np.sqrt(kappa)]])
        rhs = np.r_[y, np.sqrt(kappa)]
    res = lsq_linear(A, rhs, bounds=(0, np.inf))
    lam, gam = res.x[:48], res.x[48]
    # slots never seen in C (e.g. no non-working day): fall back to the mean of the observed slots of the same kind
    seen = S.sum(0) > 0
    for k in (range(0, 24), range(24, 48)):
        k = np.array(list(k))
        if (~seen[k]).any() and seen[k].any():
            lam[k[~seen[k]]] = lam[k[seen[k]]].mean()
    return lam, gam


def est_maxplus(b, C, out=None, params=None):
    out = b.y2 if out is None else out
    lam, gam = params if params is not None else maxplus_fit(b, C)
    est = lam[vsm.cal(out.index)["slot"]] + gam * b.sig.hvac_phys(out)
    return np.clip(est, 0.0, out["total"].to_numpy())


def gate(d, delta):
    return np.exp(-np.maximum(0.0, d - delta) / max(delta, 1e-9))


# ----------------------------------------------------------------------------
# Conformal intervals (leave-one-week-out on C), standard and coverage-adaptive
# ----------------------------------------------------------------------------
def conformal(b, weeks, fit_predict, d_y2, delta, levels=(0.8, 0.9)):
    """fit_predict(C_train, frame) -> estimate on frame. Returns dict level -> (half-width array std, adaptive)."""
    weeks = sorted(set(weeks))
    if len(weeks) < 2:
        return None
    res, sc = [], []
    for w in weeks:
        tr = [x for x in weeks if x != w]
        Ctr, Cte = b.calib(tr), b.calib([w])
        v = vsm.valid_mask(Cte)
        r = np.abs(fit_predict(Ctr, Cte) - Cte["hvac"].to_numpy())[v]
        dw = b.D[tr][:, w * WEEK:(w + 1) * WEEK].min(0)[v]
        res.append(r)
        sc.append(1.0 + np.maximum(0.0, dw - delta) / delta)
    res, sc = np.concatenate(res), np.concatenate(sc)
    s_y2 = 1.0 + np.maximum(0.0, d_y2 - delta) / delta
    out = {}
    n = len(res)
    for lv in levels:
        k = min(1.0, np.ceil((n + 1) * lv) / n)
        out[lv] = (np.full_like(d_y2, np.quantile(res, k)), np.quantile(res / sc, k) * s_y2)
    return out


def interval_metrics(y, est, half, mask, tag):
    y, est, half = y[mask], est[mask], half[mask]
    inside = np.abs(y - est) <= half
    return {f"picp_{tag}": inside.mean(), f"width_{tag}": 2 * half.mean() / max(y.mean(), 1e-9)}


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def metrics(b, est):
    y = b.y2["hvac"].to_numpy()
    v = b.valid[52 * WEEK:]
    m = vsm.metrics(y, est, b.y2.index, v)
    # error by month of the test year, scaled by the mean load of the whole test year
    mo = np.minimum((np.arange(len(y)) // int(24 * 30.4)), 11)
    ybar = max(y[v].mean(), 1e-9)
    for k in range(12):
        s = (mo == k) & v
        m[f"m{k + 1:02d}"] = np.abs(est[s] - y[s]).mean() / ybar if s.sum() >= 240 else np.nan
    return m


# ----------------------------------------------------------------------------
# Cross-building transfer (leave-one-building-out, Y1 of the other buildings only)
# ----------------------------------------------------------------------------
def transfer_features(df, scale):
    c = vsm.cal(df.index)
    te = vsm.eff_temp(df["t_out"])
    return np.column_stack([df["total"].to_numpy() / scale, df["t_out"].to_numpy(), te, c["hour"], c["workday"]])


def transfer_model(others):
    Xs, ys = [], []
    for o in others:
        sc = o.y1["total"][vsm.valid_mask(o.y1)].mean()
        v = vsm.valid_mask(o.y1)
        Xs.append(transfer_features(o.y1, sc)[v])
        ys.append(o.y1["hvac"].to_numpy()[v] / sc)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    return m.fit(np.vstack(Xs), np.concatenate(ys))


def est_transfer(b, model, out=None):
    out = b.y2 if out is None else out
    sc = b.y1["total"][vsm.valid_mask(b.y1)].mean()
    return np.maximum(0.0, model.predict(transfer_features(out, sc)) * sc)


def est_transfer_refit(b, model, C):
    """Stacking: gradient boosting on C with the transfer estimate as an extra input."""
    v = vsm.valid_mask(C)
    Xc = np.column_stack([raw_X(C), est_transfer(b, model, C)])[v]
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0)
    m.fit(Xc, C["hvac"].to_numpy()[v])
    return m.predict(np.column_stack([raw_X(b.y2), est_transfer(b, model, b.y2)]))


def est_fullyear(b):
    return est_gbm(b, b.y1)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_frames(folder, only=None):
    import json
    from pathlib import Path
    folder = Path(folder)
    meta = json.loads((folder / "frames_meta.json").read_text())
    out = []
    for p in sorted(folder.glob("*.csv")):
        if p.stem not in meta or (only and not any(s in p.stem for s in only)):
            continue
        f = pd.read_csv(p, index_col=0, parse_dates=True)
        f["valid"] = f["valid"].astype(bool)
        m = meta[p.stem]
        lat = m.get("lat")
        if lat is None and "Australia" in m.get("tz", ""):
            lat = -33.9
        out.append((p.stem, f, m.get("calib_starts") or {}, lat, m))
    return out


def week_chunks(cov):
    """Split covariates (n_cov, n) into weekly blocks; the last block is padded by repeating its last hour."""
    out = []
    for s in range(0, cov.shape[1], WEEK):
        c = cov[:, s:s + WEEK]
        if c.shape[1] < WEEK:
            c = np.concatenate([c, np.repeat(c[:, -1:], WEEK - c.shape[1], axis=1)], axis=1)
        out.append(np.ascontiguousarray(c))
    return out
