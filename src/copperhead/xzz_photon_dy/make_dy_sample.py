#!/usr/bin/env python3
"""Event-level photon DY estimate in Stage1 format (AN2016 steps 1-4 per event), for one year and MET variation.

Rows: the photon_dy photon selection (photon data + the subtraction.groups photon MC), every Stage1 column kept, all
MET. Each event is written once per flavour (is_mm / is_ee set) with wgt_nominal = that flavour's stored data weights
(--sequence, per jet category: the composite inclusive weights) x the photon weight; the genuine-MET MC also x
L_rec(path)/L of its trigger window and with a negative sign, so the sum of wgt_nominal is the DY estimate.
Extra columns: photon_wgt_nominal (the Stage1 wgt_nominal), photon_dy_component (data / genuine_met_mc),
photon_dy_sequence, photon_dy_variation. dilepton_mass and the lepton columns stay as stored (empty for photons).

Validation (needed for _SUCCESS, which the analysis view requires): per flavour x jet category, the summed weighted
photon data, genuine-MET MC and estimate equal stage_plots' step-4 yields (<photon_dy_weights_closure/<variation>>/
stages/stage_yields.csv, same sequence) to 1e-6, and the rows read back equal the rows written.
Output: <dilepton Stage1>/stage1_output/<year>/photon_dy_estimate/<variation>/<process>_<flavour>/part_0.parquet,
sample_yields.csv, validation.md, provenance.yaml, _SUCCESS.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.make_dy_sample --year 2018 --variation pf
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.copperhead.xzz_photon_dy import photon_dy as P

HELPER_COLS = ["weight", "abseta", "boson_pt", "MET", "MT", "process"]   # added by PhotonDY.load_photon


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", required=True)
    ap.add_argument("--variation", required=True)
    ap.add_argument("--sequence", default="an2016")
    ap.add_argument("--config", default=str(P.DEFAULT_CONFIG))
    a = ap.parse_args()
    job = P.PhotonDY(a.year, a.config, a.variation)
    out = job.out.parent.parent / "photon_dy_estimate" / a.variation
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; move it aside first")
    out.mkdir(parents=True, exist_ok=True)
    ref_path = job.out / "stages" / "stage_yields.csv"
    if not ref_path.exists():
        raise SystemExit(f"{ref_path} missing: run stage_plots --year {a.year} --variation {a.variation} first")
    W = job.load_weights(a.sequence, "data")
    flavs, jets = job.cfg["selection"]["flavours"], job.cfg["selection"]["jet_categories"]
    lumi = job.cfg["subtraction"]["lumi_fb"][str(a.year)]
    frac = np.array([lumi["paths"][w[0]] / lumi["total"] for w in job.windows])

    procs = [(p, "data") for p in P.processes(job.pbase, job.cfg["photon_data_prefix"])]
    excluded = job.cfg.get("exclude_processes") or {}
    for label in job.cfg["subtraction"]["groups"]:
        for pre in job.cfg["photon_groups"][label]:
            procs += [(p, "genuine_met_mc") for p in P.processes(job.pbase, pre) if p not in excluded]

    yields, n_written, n_selected = [], 0, 0
    for proc, comp in procs:
        df = job.load_photon(proc, all_columns=True)
        n_selected += len(df)
        pw = df["weight"].to_numpy(float)
        if comp == "genuine_met_mc":
            pw = pw * frac[df["photon_trigger_window"].astype(int).to_numpy()]
        sign = -1.0 if comp == "genuine_met_mc" else 1.0
        base = df.drop(columns=[c for c in HELPER_COLS if c in df.columns])
        for flav in flavs:
            w = job.apply_weights(df.assign(weight=pw), W[f"{flav}_{job.COMBINED}"])   # per jet category
            rows = base.assign(photon_wgt_nominal=base["wgt_nominal"], wgt_nominal=sign * w,
                               is_mm=(flav == "mumu"), is_ee=(flav == "ee"), photon_dy_component=comp,
                               photon_dy_sequence=a.sequence, photon_dy_variation=a.variation)
            d = out / f"{proc}_{flav}"
            d.mkdir()
            rows.to_parquet(d / "part_0.parquet", compression="zstd", index=False)
            n_written += len(rows)
            for jet in jets:
                m = P.jet_category(df, jet)
                yields.append({"flavour": flav, "jet": jet, "component": comp, "process": proc,
                               "sum_w": float(sign * w[m].sum()), "rows": int(m.sum())})   # as written (signed)
        job.note(f"{proc} ({comp}): {len(df)} events x {len(flavs)} flavours")

    y = pd.DataFrame(yields)
    y.to_csv(out / "sample_yields.csv", index=False)
    # ---- validation against stage_plots step 4 and the files read back
    ref = pd.read_csv(ref_path)
    ref = ref[(ref["path"] == "data") & (ref["step"] == 4)]
    g = y.groupby(["flavour", "jet", "component"])["sum_w"].sum().unstack("component").fillna(0.0)
    lines, bad = [f"# photon DY estimate sample: {a.year} {a.variation} ({a.sequence})", "",
                  f"Reference: `{ref_path}` (step 4). Tolerance 1e-6 (relative).", "",
                  "| flavour | jet | weighted photon data | ref | genuine-MET MC | ref | estimate | ref | match |",
                  "|---|---|---|---|---|---|---|---|---|"], 0
    for (flav, jet), r in g.iterrows():
        q = ref[(ref["flavour"] == flav) & (ref["jet"] == jet)]
        if q.empty:
            bad += 1
            lines.append(f"| {flav} | {jet} | missing in reference |")
            continue
        q = q.iloc[0]
        mine = (r.get("data", 0.0), -r.get("genuine_met_mc", 0.0), r.get("data", 0.0) + r.get("genuine_met_mc", 0.0))
        theirs = (q["weighted_photon"], q["genuine_mc"], q["estimate"])
        ok = all(abs(m - t) <= 1e-6 * max(1.0, abs(t)) for m, t in zip(mine, theirs))
        bad += not ok
        lines.append(f"| {flav} | {jet} | {mine[0]:.6g} | {theirs[0]:.6g} | {mine[1]:.6g} | {theirs[1]:.6g} | "
                     f"{mine[2]:.6g} | {theirs[2]:.6g} | {'OK' if ok else 'MISMATCH'} |")
    n_back = sum(len(pd.read_parquet(f, columns=["wgt_nominal"])) for f in out.glob("*/part_0.parquet"))
    ok_rows = n_back == n_written == len(flavs) * n_selected
    bad += not ok_rows
    lines += ["", f"Rows: written {n_written}, read back {n_back}, {len(flavs)} x selected events {n_selected}: "
                  f"{'OK' if ok_rows else 'MISMATCH'}", "", f"**{'PASS' if not bad else 'FAIL'}**"]
    (out / "validation.md").write_text("\n".join(lines) + "\n")
    with open(out / "provenance.yaml", "w") as f:
        yaml.safe_dump({**job.provenance(), "sequence": a.sequence, "weights": str(job.out / "weights" / a.sequence)},
                       f, sort_keys=False)
    print("\n".join(lines))
    if bad:
        raise SystemExit(f"validation failed ({bad}); no _SUCCESS written")
    (out / "_SUCCESS").write_text("")


if __name__ == "__main__":
    main()
