"""Step 7: reduce the three large datasets to small hourly tables in data/hourly/.

The raw datasets are 50 GB; the experiments only need hourly series. This writes
  data/hourly/adrenalin/<building>.csv      all hourly power/energy/flow series of every meter
  data/hourly/adrenalin/<location>_weather.csv
  data/hourly/adrenalin/*.txt               building info and meter topology (copied)
  data/hourly/lbnl59/<table>.csv            hourly means of the electricity, weather, zone and occupancy tables
  data/hourly/predis_mhi/predis_hourly.csv  hourly last value and mean of the AHU and room series
Nothing is modelled here. Safe to run again.
"""
import re
import shutil
import sys
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "hourly"
KEEP_Q = {"P", "Pt", "eP", "ePt", "aP", "iP", "iQ", "aV", "iTi", "iTo", "Pd"}


def section(t):
    print(f"\n===== {t} =====", flush=True)


def adrenalin():
    section("ADRENALIN -> hourly tables")
    root = HERE / "data" / "adrenalin"
    out = OUT / "adrenalin"
    out.mkdir(parents=True, exist_ok=True)
    for doc in list(root.rglob("*building_info.txt")) + list(root.rglob("*topology.txt")) + list(root.rglob("*metadata*.txt")):
        shutil.copyfile(doc, out / doc.name)
    for f in ("README.md", "ADRENALIN - Data keys.csv", "ADRENALIN_data_description.pdf"):
        if (root / f).exists():
            shutil.copyfile(root / f, out / f)
    pat = re.compile(r"adrenalin\.1h\.(L\d+)\.(B\d+)\.([A-Z]+\d+)\.([A-Za-z0-9\-]+)\.csv$")
    groups = {}
    for p in root.rglob("adrenalin.1h.*.csv"):
        m = pat.search(p.name)
        if m and m.group(4) in KEEP_Q:
            groups.setdefault(f"{m.group(1)}_{m.group(2)}", []).append((f"{m.group(3)}.{m.group(4)}", p))
    for bld, items in sorted(groups.items()):
        cols = {}
        for name, p in sorted(items):
            try:
                d = pd.read_csv(p)
                s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(),
                              index=pd.to_datetime(d.iloc[:, 0], utc=True, errors="coerce"))
                cols[name] = s[~s.index.isna()].groupby(level=0).last()
            except Exception as e:
                print(f"   {bld} {name}: unreadable {e!r}")
        df = pd.DataFrame(cols).sort_index()
        df.index = df.index.tz_convert(None)
        df.index.name = "time_utc"
        df.to_csv(out / f"{bld}.csv", float_format="%.6g")
        print(f"  {bld}: {df.shape[1]} series, {len(df)} hours, {df.index.min()} -> {df.index.max()}", flush=True)
    wpat = re.compile(r"adrenalin\.1h\.(L\d+)\.(WS\d+)\.([A-Za-z]+)\.csv$")
    wg = {}
    for p in root.rglob("adrenalin.1h.*WS*.csv"):
        m = wpat.search(p.name)
        if m:
            wg.setdefault(m.group(1), []).append((f"{m.group(2)}.{m.group(3)}", p))
    for loc, items in sorted(wg.items()):
        cols = {}
        for name, p in sorted(items):
            d = pd.read_csv(p)
            s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(),
                          index=pd.to_datetime(d.iloc[:, 0], utc=True, errors="coerce"))
            cols[name] = s[~s.index.isna()].groupby(level=0).last()
        df = pd.DataFrame(cols).sort_index()
        df.index = df.index.tz_convert(None)
        df.index.name = "time_utc"
        df.to_csv(out / f"{loc}_weather.csv", float_format="%.5g")
        print(f"  {loc} weather: {list(df.columns)}, {df.index.min()} -> {df.index.max()}")
    print("ADRENALIN HOURLY OK")


def lbnl59():
    section("LBNL Building 59 -> hourly tables")
    src = next((p for p in (HERE / "data" / "lbnl59").rglob("Bldg59_clean data") if "__MACOSX" not in str(p)), None)
    if src is None:
        print("clean data folder not found")
        return
    out = OUT / "lbnl59"
    out.mkdir(parents=True, exist_ok=True)
    for p in (HERE / "data" / "lbnl59").rglob("*"):
        if p.is_file() and "__MACOSX" not in str(p) and p.suffix.lower() in (".xlsx", ".txt", ".json", ".ttl", ".docx"):
            shutil.copyfile(p, out / p.name.replace(" ", "_"))
    for name in ("ele", "site_weather", "zone_temp_interior", "zone_co2", "occ", "wifi", "ashp_meter",
                 "zone_temp_sp_c", "zone_temp_sp_h", "rtu_sa_t", "rtu_oa_t", "rtu_fan_spd"):
        p = src / f"{name}.csv"
        if not p.exists():
            print("   missing", name)
            continue
        d = pd.read_csv(p)
        tcol = d.columns[0]
        d[tcol] = pd.to_datetime(d[tcol], errors="coerce")
        d = d.dropna(subset=[tcol]).set_index(tcol).apply(pd.to_numeric, errors="coerce")
        print(f"  {name}: {d.shape[1]} columns, step {d.index.to_series().diff().median()}, {d.index.min()} -> {d.index.max()}")
        print("     columns:", list(d.columns)[:60])
        print("     means  :", d.mean().round(2).head(60).to_dict())
        h = d.resample("1h").mean()
        h.index.name = "time"
        h.to_csv(out / f"{name}.csv", float_format="%.5g")
    print("LBNL HOURLY OK")


def predis():
    section("PREDIS-MHI -> hourly table")
    root = HERE / "data" / "predis_mhi"
    out = OUT / "predis_mhi"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("predis-mhi.ttl", "generate.py"):
        if (root / f).exists():
            shutil.copyfile(root / f, out / f)
    want = ("AHU Power", "Cooling energy of the AHU", "Heating energy of the AHU", "Cooling energy", "Heating energy",
            "HVAC Power", "Indoor ambient temperature", "Supply air temperature at AHU", "Return air temeprature at AHU",
            "Inlet Air flow at AHU", "Outlet Air flow at AHU", "Water flow at AHU",
            "Hot temperature - Setpoint", "Cold Temperature - Setpoint")
    cols = {}
    for p in sorted(root.rglob("*.tab")):
        if p.stem not in want:
            continue
        key = f"{p.parent.name}|{p.stem}"
        try:
            d = pd.read_csv(p)
            s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(),
                          index=pd.to_datetime(d.iloc[:, 0], errors="coerce"))
            s = s[~s.index.isna()].sort_index()
            s = s[~s.index.duplicated(keep="last")]
            step = s.index.to_series().diff().median()
            print(f"  {key}: n={len(s)}, {s.index.min()} -> {s.index.max()}, median step {step}, "
                  f"min {s.min():.3g}, median {s.median():.3g}, max {s.max():.3g}", flush=True)
            cols[key + "|last"] = s.resample("1h").last()
            cols[key + "|mean"] = s.resample("1h").mean()
        except Exception as e:
            print(f"   {key}: unreadable {e!r}")
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "time"
    df.to_csv(out / "predis_hourly.csv", float_format="%.6g")
    print(f"  wrote {df.shape[1]} series, {len(df)} hours")
    print("PREDIS HOURLY OK")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (lbnl59, predis, adrenalin):
        try:
            fn()
        except Exception:
            traceback.print_exc()
            print("PART FAILED", flush=True)
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"\ndata/hourly total: {total >> 20} MB in {sum(1 for p in OUT.rglob('*') if p.is_file())} files")
    section("step 7 finished")
