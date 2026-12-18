"""Protocol v2 experiments (coverage, campaign design, intervals, max-plus, TSFMs).

  python run_cov.py --model fast     --out results_cov      # label-free, regressors, max-plus, hybrid, transfer, conformal
  python run_cov.py --model chronos2 --out results_cov
  python run_cov.py --model tfm3     --out results_cov
  python run_cov.py --model lora     --out results_cov      # Chronos-2 + LoRA, season and two-season, L = 4
  python run_cov.py --model ablation --out results_cov      # Cohort A: TimesFM 3.0 physics covariates, guard, TimesFM 2.5
Rows: one per (building, method, campaign). Results per model and building in <out>/<model>/<building>.csv;
a building whose file exists is skipped, so a stopped job can be restarted.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import covlib as cl
import vsm

WEEK = 168
COHORTS = {"A": "frames", "B": "frames_b"}


def base_row(b, cohort, d, cov, cov_plan):
    return dict(building=b.name, cohort=cohort, design=d["design"], K=d["K"], L=d["L"], tag=d["tag"],
                weeks=" ".join(map(str, d["weeks"])), kappa=cov["kappa"], kappa_w=cov["kappa_w"],
                novelty=cov["novelty"], delta=cov["delta"], kappa_w_plan=cov_plan["kappa_w"])


def tsfm_designs(b):
    out = []
    for L in (2, 4, 8):
        out += [d for d in cl.designs(b, L, n_random=0) if d["design"] != "visit-aligned" or L == 4]
    return out


def run_fast(blds, cohort, outdir):
    others = {b.name: [o for o in blds if o.name != b.name and not o.name.endswith("-process")] for b in blds}
    for b in blds:
        f = outdir / f"{b.name}.csv"
        if f.exists():
            continue
        t = time.time()
        rows = []
        one = dict(design="none", K=0, L=0, tag="", weeks=[])
        none_cov = dict(kappa=np.nan, kappa_w=np.nan, novelty=np.nan, delta=np.nan)
        for meth, est in (("Energy signature", cl.est_signature(b)), ("Base-load subtraction", cl.est_baseload(b))):
            rows.append(base_row(b, cohort, one, none_cov, none_cov) | dict(method=meth) | cl.metrics(b, est))
        rows.append(base_row(b, cohort, dict(one, design="full-year", L=52), none_cov, none_cov)
                    | dict(method="Full year of labels") | cl.metrics(b, cl.est_fullyear(b)))
        tm = cl.transfer_model(others[b.name]) if others[b.name] else None
        if tm is not None:
            rows.append(base_row(b, cohort, dict(one, design="transfer"), none_cov, none_cov)
                        | dict(method="Cross-building transfer") | cl.metrics(b, cl.est_transfer(b, tm)))
        for L in (1, 2, 4, 8):
            for d in cl.designs(b, L, n_random=10):
                C = b.calib(d["weeks"])
                if vsm.valid_mask(C).mean() < 0.8:
                    continue
                cov, dist, delta = b.coverage(d["weeks"])
                cov_plan = b.coverage(d["weeks"], target="y1")[0]
                br = base_row(b, cohort, d, cov, cov_plan)
                d2 = dist[52 * WEEK:]
                g = cl.gate(d2, delta)
                ests = {"Ridge": cl.est_ridge(b, C), "Gradient boosting": cl.est_gbm(b, C),
                        "Physics + calibration": cl.est_physcal(b, C), "Max-plus": cl.est_maxplus(b, C)}
                ests["Hybrid (GB + max-plus)"] = g * ests["Gradient boosting"] + (1 - g) * ests["Max-plus"]
                if tm is not None and L == 4 and d["design"] in ("season", "two-season"):
                    ests["Transfer + refit on C"] = cl.est_transfer_refit(b, tm, C)
                for meth, est in ests.items():
                    r = br | dict(method=meth, gate_mean=float(g[b.valid[52 * WEEK:]].mean())) | cl.metrics(b, est)
                    if meth in ("Gradient boosting", "Max-plus", "Hybrid (GB + max-plus)") and L >= 2 and d["design"] != "random":
                        fp = {"Gradient boosting": lambda Ct, Ce: cl.est_gbm(b, Ct, Ce),
                              "Max-plus": lambda Ct, Ce: cl.est_maxplus(b, Ct, Ce),
                              "Hybrid (GB + max-plus)": None}[meth]
                        if fp is None:  # hybrid: gate computed against the training weeks
                            def fp(Ct, Ce, _d=d):
                                ws = sorted(set(_d["weeks"]) - set(_week_ids(b, Ce)))
                                dd = b.D[ws][:, _rows(b, Ce)].min(0)
                                gg = cl.gate(dd, delta)
                                return gg * cl.est_gbm(b, Ct, Ce) + (1 - gg) * cl.est_maxplus(b, Ct, Ce)
                        ci = cl.conformal(b, d["weeks"], fp, d2, delta)
                        if ci:
                            y, v = b.y2["hvac"].to_numpy(), b.valid[52 * WEEK:]
                            for lv, (hs, ha) in ci.items():
                                r |= cl.interval_metrics(y, est, hs, v, f"conf{int(lv * 100)}")
                                r |= cl.interval_metrics(y, est, ha, v, f"adapt{int(lv * 100)}")
                    rows.append(r)
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"fast {b.name}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def _week_ids(b, frame):
    return sorted({int((t - b.t0).days // 7) for t in frame.index[::WEEK]})


def _rows(b, frame):
    return np.array([int((t - b.t0) / pd.Timedelta(hours=1)) for t in frame.index])


def run_tsfm(blds, cohort, outdir, model_name):
    import tsfm
    model = {"chronos2": tsfm.Chronos2, "tfm3": tsfm.TimesFM3}[model_name]()
    label = {"chronos2": "Chronos-2", "tfm3": "TimesFM 3.0"}[model_name]
    for b in blds:
        f = outdir / f"{b.name}.csv"
        if f.exists():
            continue
        t, rows = time.time(), []
        for d in tsfm_designs(b):
            C = b.calib(d["weeks"])
            if vsm.valid_mask(C).mean() < 0.8:
                continue
            cov, dist, delta = b.coverage(d["weeks"])
            br = base_row(b, cohort, d, cov, b.coverage(d["weeks"], target="y1")[0])
            d2 = dist[52 * WEEK:]
            g = cl.gate(d2, delta)
            est, q = tsfm.run_campaign(model, b, d["weeks"])
            mp = cl.est_maxplus(b, C)
            y, v = b.y2["hvac"].to_numpy(), b.valid[52 * WEEK:]
            r = br | dict(method=label) | cl.metrics(b, est)
            if q is not None:
                r |= cl.interval_metrics(y, est, (q[0.9] - q[0.1]) / 2, v, "native80")
                r |= cl.interval_metrics(y, est, (q[0.95] - q[0.05]) / 2, v, "native90")
                for lv, lo, hi in ((80, 0.1, 0.9), (90, 0.05, 0.95)):
                    inside = ((y >= q[lo]) & (y <= q[hi]))[v]
                    r[f"picp_nativeq{lv}"] = inside.mean()
            ci = cl.conformal(b, d["weeks"], tsfm.loo_week_predictor(model, b), d2, delta)
            if ci:
                for lv, (hs, ha) in ci.items():
                    r |= cl.interval_metrics(y, est, hs, v, f"conf{int(lv * 100)}")
                    r |= cl.interval_metrics(y, est, ha, v, f"adapt{int(lv * 100)}")
            rows.append(r)
            rows.append(br | dict(method=f"Hybrid ({label} + max-plus)", gate_mean=float(g[v].mean()))
                        | cl.metrics(b, g * est + (1 - g) * mp))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"{model_name} {b.name}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def run_lora(blds, cohort, outdir, steps=100):
    import tsfm
    model = tsfm.Chronos2()
    for b in blds:
        f = outdir / f"{b.name}.csv"
        if f.exists():
            continue
        t, rows = time.time(), []
        for d in cl.designs(b, 4, n_random=0):
            if d["design"] not in ("season", "two-season"):
                continue
            C = b.calib(d["weeks"])
            if vsm.valid_mask(C).mean() < 0.8:
                continue
            cov, dist, delta = b.coverage(d["weeks"])
            br = base_row(b, cohort, d, cov, b.coverage(d["weeks"], target="y1")[0])
            pipe = model.finetune(C["hvac"].to_numpy(), tsfm.covariates(b, C), steps=steps)
            est, _ = tsfm.run_campaign(model, b, d["weeks"], pipe=pipe)
            rows.append(br | dict(method="Chronos-2 + LoRA") | cl.metrics(b, est))
            del pipe
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"lora {b.name}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def run_ablation(blds, cohort, outdir):
    """Cohort A, L = 4, season and two-season: TimesFM 3.0 with physics covariates, guard on/off; TimesFM 2.5 residual."""
    import tsfm
    t3, t25 = tsfm.TimesFM3(), vsm.TimesFM25Backend()
    for b in blds:
        f = outdir / f"{b.name}.csv"
        if f.exists():
            continue
        t, rows = time.time(), []
        for d in cl.designs(b, 4, n_random=0):
            if d["design"] not in ("season", "two-season"):
                continue
            C = b.calib(d["weeks"])
            if vsm.valid_mask(C).mean() < 0.8:
                continue
            cov, _, _ = b.coverage(d["weeks"])
            br = base_row(b, cohort, d, cov, b.coverage(d["weeks"], target="y1")[0])
            guard = vsm.fit_guard(C, b.sig)
            gapply = lambda e: np.concatenate([guard.apply(e[s:s + WEEK], b.y2.iloc[s:s + WEEK], b.sig)
                                               for s in range(0, len(e), WEEK)])
            ests = {}
            ests["TimesFM 3.0, raw"] = tsfm.run_campaign(t3, b, d["weeks"], "raw")[0]
            ests["TimesFM 3.0, physics"] = tsfm.run_campaign(t3, b, d["weeks"], "phys")[0]
            pc_y2, pc_c = cl.est_physcal(b, C), cl.est_physcal(b, C, out=C)
            res = t25.forecast((C["hvac"].to_numpy() - pc_c).astype(np.float32), WEEK)
            ests["TimesFM 2.5, residual"] = pc_y2 + np.resize(res, len(pc_y2))
            for k in list(ests):
                ests[k + " + guard"] = gapply(ests[k])
            ests["Gradient boosting + guard"] = gapply(cl.est_gbm(b, C))
            for k, e in ests.items():
                rows.append(br | dict(method=k) | cl.metrics(b, e))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"ablation {b.name}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["fast", "chronos2", "tfm3", "lora", "ablation"])
    ap.add_argument("--cohorts", default="A,B")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default="results_cov")
    a = ap.parse_args()
    for cohort in a.cohorts.split(","):
        fr = cl.load_frames(COHORTS[cohort], only=a.only.split(",") if a.only else None)
        blds = [cl.Building(f, name, cs, lat) for name, f, cs, lat, _ in fr]
        outdir = Path(a.out) / a.model
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"cohort {cohort}: {len(blds)} buildings", flush=True)
        if a.model == "fast":
            run_fast(blds, cohort, outdir)
        elif a.model in ("chronos2", "tfm3"):
            run_tsfm(blds, cohort, outdir, a.model)
        elif a.model == "lora":
            run_lora(blds, cohort, outdir)
        elif a.model == "ablation" and cohort == "A":
            run_ablation(blds, cohort, outdir)


if __name__ == "__main__":
    main()
