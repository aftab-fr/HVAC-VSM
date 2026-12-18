"""Build one standard hourly frame per building: total, hvac, t_out, valid (and zone_t where available).

Inputs are the hourly tables written by step7.py (data/hourly) and the GreEn-ER dataset.
Every choice of meters is listed in BUILDINGS below so it can be checked against the dataset documents.
Run:  python build_frames.py <data_dir> <out_dir>     (data_dir contains hourly/ and greener/...)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AU = {"summer": "2021-01-04", "autumn": "2021-04-05", "winter": "2021-07-05", "spring": "2021-10-04"}

# series spec: "<meter>.<quantity>" ; prefix "d:" means a cumulative counter that must be differenced
BUILDINGS = {
    "ADR-L01-B01": dict(src="L01_B01", loc="L01", tz="Australia/Sydney", starts=AU, kind="electric",
                        desc="Office, Australia, 15,000 m2. Main = two main supplies; HVAC = four motor-control boards marked temperature dependent.",
                        total=["EM001.P", "EM002.P"], hvac=["ES029.P", "ES030.P", "ES034.P", "ES035.P"]),
    "ADR-L03-B02": dict(src="L03_B02", loc="L03", tz="Europe/Copenhagen", kind="heat",
                        starts={"winter": "2021-01-04", "spring": "2021-04-05", "summer": "2021-07-05", "autumn": "2021-10-04"},
                        desc="Building of unknown use, Denmark. Main = combined electricity and district heating; HVAC = district heating.",
                        total=["EM01.P"], hvac=["DHM01.iQ"]),
    "ADR-L10-B01": dict(src="L10_B01", loc="L10", tz="Europe/Oslo", kind="heat+cool",
                        desc="Office, Nordic, 18,000 m2. Main = electricity + district heating + district cooling (built here, because the "
                             "published virtual main equals the heat meter alone); HVAC = district heating + district cooling.",
                        total=["EM02.P", "DHM01.iP", "DCM01.iP"], hvac=["DHM01.iP", "DCM01.iP"]),
    "ADR-L14-B01": dict(src="L14_B01", loc="L14", tz="Europe/Oslo", kind="electric",
                        desc="School, Nordic, 6,084 m2. Main = electricity import; HVAC = heat pump + electric boiler.",
                        total=["EM01.Pt"], hvac=["ES01.Pt", "ES02.Pt"]),
    "ADR-L14-B02": dict(src="L14_B02", loc="L14", tz="Europe/Oslo", kind="electric",
                        desc="Nursing home, Nordic, 2,700 m2. Main = electricity; HVAC = heat pump (the only meter marked temperature dependent).",
                        total=["EM01.Pt"], hvac=["ES01.Pt"]),
    "ADR-L14-B03": dict(src="L14_B03", loc="L14", tz="Europe/Oslo", kind="heat",
                        desc="School, Nordic, 6,574 m2. Main = combined electricity and district heating; HVAC = district heating.",
                        total=["EM01.Pt"], hvac=["HM01.iQ"]),
    "ADR-L14-B04": dict(src="L14_B04", loc="L14", tz="Europe/Oslo", kind="heat",
                        desc="Office, Nordic, 11,502 m2. Main = combined electricity and district heating; HVAC = total heat.",
                        total=["EM01.Pt"], hvac=["HS01.iQ"]),
}
EXCLUDED = {
    "L02_B01": "main-meter series is frozen at a constant value for months at a time",
    "L09_B01": "the HVAC board reads as much energy as the main meter, so the hierarchy is inconsistent",
    "L03_B01": "one year of data only", "L05_B01": "seven months of main-meter data (2008)", "L05_B02": "no meter topology published",
    "L06_B01": "net meter with PV and mostly missing boiler series", "L07_B01": "sub-meters sum to more than the main meter",
    "L08_B01": "14 months, grid import/export with PV and storage", "L11_B01": "temperature-dependent heat meters mostly missing and ventilation meters in an undocumented unit",
    "L11_B02": "published main is smaller than its heat sub-meters", "L14_B05": "heat series identical to building L14_B04",
}


def series(d, spec):
    diff = spec.startswith("d:")
    s = d[spec[2:] if diff else spec].astype(float)
    if diff:
        s = s.where(s.diff().fillna(0) >= 0).diff()   # counter resets and missing readings become NaN
    return s


def clean(df, extra_valid=None):
    """Flag implausible hours, fill them so the series stays contiguous, keep the flag."""
    v = df[["total", "hvac", "t_out"]].notna().all(axis=1) & (df["total"] > 0) & (df["hvac"] >= 0)
    for c in ("total", "hvac"):
        hi = df.loc[v, c].quantile(0.995)
        v &= df[c] <= 4 * max(hi, 1e-6)                # isolated spikes
    v &= df["hvac"] <= 1.02 * df["total"]              # HVAC cannot exceed the main meter
    flat = df["total"].diff().abs() < 1e-9             # a main meter frozen for 6 hours or more
    run = flat.groupby((~flat).cumsum()).transform("sum")
    v &= ~(flat & (run >= 6))
    if extra_valid is not None:
        v &= extra_valid
    idx = v[v].index
    df, v = df.loc[idx[0]:idx[-1]].copy(), v.loc[idx[0]:idx[-1]]
    how = df.index.dayofweek * 24 + df.index.hour
    for c in [c for c in df.columns]:
        s = df[c].where(v) if c in ("total", "hvac") else df[c]
        df[c] = s.interpolate(limit=6, limit_direction="both").fillna(s.groupby(how).transform("median")).ffill().bfill()
    df["valid"] = v.astype(int)
    return df


def to_local(df, tz):
    df = df.copy()
    df.index = df.index.tz_localize("UTC").tz_convert(tz).tz_localize(None)
    df = df[~df.index.duplicated(keep="first")]
    return df.reindex(pd.date_range(df.index.min().ceil("h"), df.index.max().floor("h"), freq="h"))


def adrenalin(hourly, name, cfg):
    d = pd.read_csv(hourly / "adrenalin" / f"{cfg['src']}.csv", index_col=0, parse_dates=True)
    w = pd.read_csv(hourly / "adrenalin" / f"{cfg['loc']}_weather.csv", index_col=0, parse_dates=True)
    df = pd.DataFrame({"total": sum(series(d, s) for s in cfg["total"]), "hvac": sum(series(d, s) for s in cfg["hvac"])})
    df["t_out"] = w["WS01.T"].reindex(df.index)
    return clean(to_local(df, cfg["tz"]))


def lbnl59(hourly):
    e = pd.read_csv(hourly / "lbnl59" / "ele.csv", index_col=0, parse_dates=True)
    w = pd.read_csv(hourly / "lbnl59" / "site_weather.csv", index_col=0, parse_dates=True)
    z = pd.read_csv(hourly / "lbnl59" / "zone_temp_interior.csv", index_col=0, parse_dates=True)
    df = pd.DataFrame({"total": e[["mels_S", "lig_S", "mels_N", "hvac_N", "hvac_S"]].sum(axis=1, min_count=5),
                       "hvac": e[["hvac_N", "hvac_S"]].sum(axis=1, min_count=2)})
    df["t_out"] = w["air_temp_set_1"].reindex(df.index)
    df["zone_t"] = z.mean(axis=1).reindex(df.index)
    df = df.loc["2018-01-01":"2019-12-31 23:00"]       # 2020 is left out: pandemic occupancy
    return clean(df.asfreq("h"))


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    frames = {}
    for name, cfg in BUILDINGS.items():
        frames[name] = adrenalin(data_dir / "hourly", name, cfg)
        meta[name] = {k: cfg[k] for k in ("desc", "kind", "tz", "total", "hvac")} | {"calib_starts": cfg.get("starts", {}), "dataset": "ADRENALIN"}
    frames["LBNL-B59"] = lbnl59(data_dir / "hourly")
    meta["LBNL-B59"] = dict(dataset="LBNL Building 59", kind="electric", tz="America/Los_Angeles", calib_starts={},
                            desc="Office, Berkeley, USA. Main = sum of the five published end-use meters (north-wing lighting is not "
                                 "published); HVAC = the two HVAC meters. Zone temperature = mean of 16 interior loggers. 2018-2019.",
                            total=["mels_S", "lig_S", "mels_N", "hvac_N", "hvac_S"], hvac=["hvac_N", "hvac_S"], sensors=["zone_t"])
    g = data_dir / "greener" / "Dataset_GreEnER_x"
    if g.exists():
        import greener
        for nm, hv, d in (("GreEn-ER", greener.HVAC, "air handling units, exhaust fans and chillers"),
                          ("GreEn-ER-process", greener.HVAC_WITH_PROCESS, "as GreEn-ER plus the two process-cooling boards")):
            f = greener.load_greener(str(g), hvac=hv, name=nm)
            frames[nm] = f.assign(valid=f["valid"].astype(int))
            meta[nm] = dict(dataset="GreEn-ER", kind="electric", tz="Europe/Paris", calib_starts=f.attrs["calib_starts"],
                            desc=f"University building, Grenoble, France, 22,000 m2. Main = meters 771 + 585; HVAC = {d}.",
                            total=list(greener.MAIN), hvac=list(hv))
    rows = []
    for name, f in frames.items():
        f.index.name = "time"
        f.round(4).to_csv(out_dir / f"{name}.csv")
        v = f["valid"].astype(bool)
        d = f[v]
        daily = d.resample("D").mean()
        rows.append(dict(building=name, first=str(f.index[0])[:10], last=str(f.index[-1])[:10], months=round(len(f) / 730, 1),
                         valid_pct=round(100 * v.mean(), 1), total_kW=round(d["total"].mean(), 1), hvac_kW=round(d["hvac"].mean(), 1),
                         hvac_share_pct=round(100 * d["hvac"].sum() / d["total"].sum(), 1),
                         corr_hvac_temp=round(daily["hvac"].corr(daily["t_out"]), 2), kind=meta[name]["kind"]))
    meta["_excluded_adrenalin"] = EXCLUDED
    (out_dir / "frames_meta.json").write_text(json.dumps(meta, indent=1))
    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "frames_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
