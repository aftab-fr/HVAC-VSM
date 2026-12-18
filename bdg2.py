"""Cohort B: build standard building frames from the Building Data Genome Project 2 (BDG2).

  python bdg2.py data/bdg2 frames_b [--per-site 5] [--seed 0]

A building is eligible when it has an electricity meter and at least one thermal meter
(chilled water, hot water or steam). As for the combined ADRENALIN totals, the main meter is
electricity + thermal meters and the HVAC target is the sum of the thermal meters (all in kWh
per hour in the cleaned BDG2 files). Cleaning follows Cohort A: an hour is invalid when a value
or the outdoor temperature is missing, when the main meter is frozen for 6 h or more, or when a
value exceeds four times its 99.5th percentile. Kept: >= 85% valid hours in each of 2016 and 2017
and an HVAC share between 5% and 80% (above that the main meter is almost the target itself). At most --per-site buildings per site are drawn at random
(fixed seed) so that no single campus dominates the cohort.
Writes one CSV per building (time,total,hvac,t_out,valid), frames_meta.json and selection.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THERMAL = ["chilledwater", "hotwater", "steam"]


def frozen(x: pd.Series, hours=6) -> np.ndarray:
    run = (x.diff() != 0).cumsum()
    size = x.groupby(run).transform("size")
    return (size >= hours).to_numpy()


def main(src, dst, per_site=5, seed=0):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(src / "metadata.csv").set_index("building_id")
    wx = pd.read_csv(src / "weather.csv", parse_dates=["timestamp"])
    tout = wx.pivot_table(index="timestamp", columns="site_id", values="airTemperature")
    elec = pd.read_csv(src / "electricity_cleaned.csv", index_col=0, parse_dates=True)
    th = {k: pd.read_csv(src / f"{k}_cleaned.csv", index_col=0, parse_dates=True) for k in THERMAL}
    idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    rows, frames = [], {}
    for b in elec.columns:
        have = [k for k in THERMAL if b in th[k].columns and th[k][b].notna().mean() > 0.5]
        if not have or b not in meta.index:
            continue
        site = meta.loc[b, "site_id"]
        if site not in tout.columns:
            continue
        e = elec[b].reindex(idx)
        h = sum(th[k][b].reindex(idx) for k in have)
        t = tout[site].reindex(idx).interpolate(limit=3)
        f = pd.DataFrame({"total": e + h, "hvac": h, "t_out": t}, index=idx)
        bad = f.isna().any(axis=1).to_numpy() | (f[["total", "hvac"]] < 0).any(axis=1).to_numpy()
        for c in ("total", "hvac"):
            bad |= (f[c] > 4 * f[c].quantile(0.995)).to_numpy()
        bad |= frozen(f["total"].ffill())
        f["valid"] = ~bad
        yr = f.index.year
        v16, v17 = f.valid[yr == 2016].mean(), f.valid[yr == 2017].mean()
        share = f.hvac[f.valid].sum() / max(f.total[f.valid].sum(), 1e-9)
        ok = v16 >= 0.85 and v17 >= 0.85 and 0.05 <= share <= 0.80
        daily = f[f.valid].resample("D").mean()
        rows.append(dict(building=b, site=site, use=meta.loc[b, "primaryspaceusage"], thermal="+".join(have),
                         valid16=round(v16, 3), valid17=round(v17, 3), share=round(share, 3),
                         corr_hvac_temp=round(daily.hvac.corr(daily.t_out), 2) if len(daily) > 30 else np.nan,
                         eligible=ok))
        if ok:
            frames[b] = f
    sel = pd.DataFrame(rows)
    elig = sel[sel.eligible]
    rng = np.random.default_rng(seed)
    pick = []
    for site, g in elig.groupby("site"):
        names = sorted(g.building)
        pick += list(rng.choice(names, size=min(per_site, len(names)), replace=False))
    sel["selected"] = sel.building.isin(pick)
    sel.to_csv(dst / "selection.csv", index=False)
    out_meta = {}
    for b in sorted(pick):
        f = frames[b].copy()
        f["total"], f["hvac"], f["t_out"] = (f[c].interpolate(limit_direction="both") for c in ("total", "hvac", "t_out"))
        f["valid"] = f["valid"].astype(int)
        name = "BDG2-" + b
        f.to_csv(dst / f"{name}.csv", index_label="time", float_format="%.4f")
        r = sel.set_index("building").loc[b]
        out_meta[name] = {"desc": f"BDG2 {r.use}, site {r.site}. Main = electricity + {r.thermal}; HVAC = {r.thermal}.",
                          "kind": r.thermal, "tz": str(meta.loc[b, "timezone"]), "calib_starts": {},
                          "dataset": "BDG2", "site": r.site, "lat": float(meta.loc[b, "lat"]) if pd.notna(meta.loc[b, "lat"]) else None}
    (dst / "frames_meta.json").write_text(json.dumps(out_meta, indent=1))
    print(f"buildings with electricity + thermal: {len(sel)}; eligible: {len(elig)} on {elig.site.nunique()} sites; selected: {len(pick)}")
    print(elig.groupby("site").agg(n=("building", "size"), thermal=("thermal", lambda s: ",".join(sorted(set(s)))),
                                    share=("share", "median"), r=("corr_hvac_temp", "median")).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    per = int(a[a.index("--per-site") + 1]) if "--per-site" in a else 5
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    main(a[0], a[1], per, seed)
