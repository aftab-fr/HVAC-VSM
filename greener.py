"""GreEn-ER loader (Mendeley Data, DOI 10.17632/h8mmnthn5w.1).

The files hold cumulative kWh counters with 1 kWh resolution, sampled every 10 minutes
(the notebooks shipped with the data take the difference, and so do we).

Cleaning is done on the counters so that energy is conserved:
  1. keep the last reading of every hour and take the hourly difference (kWh per hour = mean kW);
  2. an hour is invalid if a reading is missing or the counter went backwards;
  3. main meters never rest, so a counter that stays flat for >= 3 hours has lost communication:
     the flat run and the hour that absorbs the backlog are invalid;
  4. sub-meters legitimately read zero at night, so there a backlog dump is detected by size:
     an hour above 2 x the meter's 99th percentile is invalid together with the zero run before it;
  5. an hour where HVAC exceeds the whole building is invalid.
Invalid hours are filled by interpolation so the series stays contiguous, and flagged in `valid`.

Meters (from the dataset notebooks)
  main : 771 (TGBT1) + 585 (TGBT2) = whole building
  HVAC : 785, 788, 789, 790 (four air handling unit boards), 793 (exhaust fans), 840 (chiller board)
  Heating and cooling energy otherwise come from a district network and are not on these meters.
  Not included: 791 "AEC PAC Process" and 792 "Armoire CVC Process" (process cooling for the labs).
"""
import glob

import numpy as np
import pandas as pd

MAIN = (771, 585)
HVAC = (785, 788, 789, 790, 793, 840)
HVAC_WITH_PROCESS = HVAC + (791, 792)


def read_counter(root, meter):
    files = sorted(set(glob.glob(f"{root}/Data/*/**/{meter}.csv", recursive=True)))
    if not files:
        raise FileNotFoundError(f"meter {meter} not found under {root}/Data")
    parts = []
    for f in files:
        d = pd.read_csv(f, sep=";", encoding="utf-8-sig", comment="#", header=0, names=["t", "v"], decimal=",")
        d["t"] = pd.to_datetime(d["t"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        d["v"] = pd.to_numeric(d["v"], errors="coerce")
        parts.append(d.dropna())
    return pd.concat(parts).drop_duplicates("t").set_index("t")["v"].sort_index()


def _zero_run_before(flag_hours, p):
    """Extend each flagged hour backwards over the run of zeros that precedes it."""
    out = flag_hours.to_numpy().copy()
    z = (p.to_numpy() == 0)
    for i in np.flatnonzero(flag_hours.to_numpy()):
        j = i - 1
        while j >= 0 and z[j]:
            out[j] = True
            j -= 1
    return pd.Series(out, index=flag_hours.index)


def hourly_power(counter, idx, always_on):
    c = counter.resample("1h", label="right", closed="right").last().reindex(idx)
    p = c.diff()
    valid = c.notna() & c.shift(1).notna() & (p >= 0)
    if always_on:
        flat = (p == 0)
        run = flat.groupby((~flat).cumsum()).transform("sum")
        frozen = flat & (run >= 3)
        valid &= ~(frozen | (frozen.shift(1, fill_value=False) & ~frozen))
    else:
        dump = p > 2 * max(p[valid].quantile(0.99), 5.0)
        valid &= ~_zero_run_before(dump, p)
    return p.where(valid), valid


def load_greener(root, hvac=HVAC, name="GreEn-ER", start="2017-01-01", end="2018-12-31 23:00"):
    idx = pd.date_range(start, end, freq="h")
    cols, ok = {}, pd.Series(True, index=idx)
    for m in MAIN:
        cols[f"m{m}"], v = hourly_power(read_counter(root, m), idx, always_on=True)
        ok &= v
    for m in hvac:
        cols[f"h{m}"], v = hourly_power(read_counter(root, m), idx, always_on=False)
        ok &= v
    df = pd.DataFrame(cols)
    df["total"] = df[[f"m{m}" for m in MAIN]].sum(axis=1, min_count=len(MAIN))
    df["hvac"] = df[[f"h{m}" for m in hvac]].sum(axis=1, min_count=len(hvac))
    temps = []
    for f in sorted(glob.glob(f"{root}/Data/*/Temp.csv")):
        d = pd.read_csv(f, sep=";", decimal=",", encoding="utf-8-sig")
        d.columns = ["t", "t_out"]
        d["t"] = pd.to_datetime(d["t"], format="%d/%m/%Y %H:%M", errors="coerce")
        temps.append(d.dropna())
    t = pd.concat(temps).drop_duplicates("t").set_index("t")["t_out"].sort_index().reindex(idx)
    df["t_out"] = t.interpolate(limit=6)
    valid = ok & df["t_out"].notna() & df["total"].notna() & df["hvac"].notna() & ~(df["hvac"] > df["total"])
    # stop at the last valid hour (one main meter stops recording in late September 2018)
    last = valid[valid].index[-1]
    df, valid = df.loc[:last], valid.loc[:last]
    out = df[["total", "hvac", "t_out"]].where(valid)
    for c in out:  # fill: short gaps by interpolation, long gaps by the same-hour-of-week median
        how = out.index.dayofweek * 24 + out.index.hour
        med = out[c].groupby(how).transform("median")
        out[c] = out[c].interpolate(limit=6, limit_direction="both").fillna(med)
    out["valid"] = valid
    out.attrs["name"] = name
    # calibration windows start where the data are clean (January and April 2017 have gaps)
    out.attrs["calib_starts"] = {"winter": "2017-02-06", "spring": "2017-05-08", "summer": "2017-07-03", "autumn": "2017-10-02"}
    return out


def summary(df):
    v = df["valid"]
    d = df[v]
    return {"hours": int(len(df)), "valid_%": round(float(100 * v.mean()), 1), "first": str(df.index[0]), "last": str(df.index[-1]),
            "total_mean_kW": round(float(d["total"].mean()), 1), "hvac_mean_kW": round(float(d["hvac"].mean()), 1),
            "hvac_share_%": round(float(100 * d["hvac"].sum() / d["total"].sum()), 1)}
