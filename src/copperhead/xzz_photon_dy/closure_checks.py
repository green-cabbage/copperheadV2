#!/usr/bin/env python3
"""Checks and summary of the photon_dy MC closure outputs (reads outputs only), per year x variation.

Checks per closure dir (closure, closure_ratio_Z_over_Gjets) and sequence:
- the weights JSON holds no weights derived on the jet-inclusive sample (each photon takes its own category's weights)
- inclusive N_Z, N_gamma and N_gamma(MET > met_split) = sum of the jet categories (flavours mumu, ee, mumu+ee; MET and MT)
- threshold scan: inclusive N_Z, N_gamma = sum of the jet categories at every threshold
Tables (closure/, --sequence, mumu+ee): chi2/ndof of MET and MT and gamma/Z above MET 100 and 200 GeV, per category.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.closure_checks --years 2017 2018 [--variations ...]
  [--sequence an2016] [--out summary.md]
Exit code 1 when a check fails or an output is missing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.copperhead.xzz_photon_dy import photon_dy as P

CLOSURE_DIRS = ("closure", "closure_ratio_Z_over_Gjets")


def close(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-6, equal_nan=True)


def check_variation(job, fails):
    """Internal checks of one year x variation; returns {sequence: (closure_summary, threshold_scan)} of closure/."""
    cats = job.subcategories()
    for jf in sorted((job.out / "weights").glob("*/photon_to_z_weights.json")):
        J = json.load(open(jf))
        bad = [f"{t}/{k}" for t in ("data", "mc") for k in J.get(t, {}) if k.endswith(f"_{job.COMBINED}")]
        if bad:
            fails.append(f"{job.year} {job.variation} {jf.parent.name}: weights derived on the inclusive sample {bad}")
    out = {}
    for mdir in CLOSURE_DIRS:
        for seq in job.sequences:
            sd = job.out / mdir / seq
            if not (sd / "closure_summary.csv").exists() or not (sd / "threshold_scan.csv").exists():
                fails.append(f"{job.year} {job.variation} {mdir}/{seq}: outputs missing")
                continue
            s = pd.read_csv(sd / "closure_summary.csv")
            t = pd.read_csv(sd / "threshold_scan.csv")
            sm = s[s.variable.isin(["MET", "MT"])]
            for col in ("N_Z", "N_gamma", "N_gamma_highMET"):
                cs = sm[sm.jet.isin(cats)].groupby(["flavour", "variable"])[col].sum(min_count=1)
                ins = sm[sm.jet == job.COMBINED].set_index(["flavour", "variable"])[col]
                if not close(ins.sort_index(), cs.loc[ins.index].sort_index()):
                    fails.append(f"{job.year} {job.variation} {mdir}/{seq}: inclusive {col} != sum of the jet categories")
            tc = t[t.jet.isin(cats)].groupby("threshold")[["N_Z", "N_gamma"]].sum()
            ti = t[t.jet == job.COMBINED].set_index("threshold")[["N_Z", "N_gamma"]]
            if not close(ti.sort_index(), tc.loc[ti.index].sort_index()):
                fails.append(f"{job.year} {job.variation} {mdir}/{seq}: threshold scan inclusive != sum of the jet categories")
            if mdir == "closure":
                out[seq] = (s, t)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", required=True)
    ap.add_argument("--variations", nargs="*", default=None, help="default: config `variations`")
    ap.add_argument("--sequence", default="an2016", help="sequence of the summary tables")
    ap.add_argument("--config", default=str(P.DEFAULT_CONFIG))
    ap.add_argument("--out", default=None, help="markdown summary (default: printed only)")
    a = ap.parse_args()
    fails, chi, gz = [], [], []
    for year in a.years:
        for v in a.variations or P.PhotonDY(year, a.config).variations:
            job = P.PhotonDY(year, a.config, v)
            res = check_variation(job, fails)
            if a.sequence not in res:
                continue
            s, t = res[a.sequence]
            jets = job.subcategories() + [job.COMBINED]
            m = s[s.flavour == "+".join(job.cfg["selection"]["flavours"])].set_index(["jet", "variable"])
            chi.append({"year": year, "variation": v, **{f"{j} {q}": m.loc[(j, q), "chi2"] / m.loc[(j, q), "ndof"]
                                                         for j in jets for q in ("MET", "MT")}})
            for thr in (100, 200):
                r = t[t.threshold == thr].set_index("jet")
                gz.append({"year": year, "variation": v, "MET >": thr, **{j: r.loc[j, "N_gamma"] / r.loc[j, "N_Z"] for j in jets}})
    L = ["# Photon-CR DY estimate: MC closure checks and summary", "", "## Checks", ""]
    L += [f"- FAIL: {f}" for f in fails] or ["- all pass: no inclusive weights derived; inclusive = sum of the jet categories"]
    L += ["", f"## chi2/ndof, {a.sequence} closure, mumu+ee", "",
          pd.DataFrame(chi).to_markdown(index=False, floatfmt=".2f") if chi else "(none)",
          "", f"## gamma/Z above the MET threshold, {a.sequence} closure, mumu+ee", "",
          pd.DataFrame(gz).to_markdown(index=False, floatfmt=".3f") if gz else "(none)",
          "", f"**{'ALL PASS' if not fails else 'FAILURES'}**"]
    text = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
