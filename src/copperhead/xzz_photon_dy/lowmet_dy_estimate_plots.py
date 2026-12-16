#!/usr/bin/env python3
"""Low-MET dilepton control plots with the photon DY estimate in place of DY MC .

Template: the run_plotter.py control plots (src/lib/histogram/plotting.py plotDataMC_compare, binning and labels from
src/lib/histogram/plot_settings_vbfCat_MVA_input.json with the XZZ overrides and the low-MET MET binning, a linear and
a _log file per variable). Region: the estimate's low-MET dilepton CR (PhotonDY.dilepton_select: photonclosure_* cuts,
MET < met_split and min dphi(jet, MET) > 0.5 on the variation's columns), per flavour x jet category.
Stack: dilepton non-DY MC (nominal weights without Z-pT; TT + ST = TOP as in run_plotter) + the step-4 DY estimate
= weighted photon data (data weights of --seq) - genuine-MET photon MC (subtraction groups, x L_rec(path)/L per trigger
window, same weights), photons with MET < met_split. Variables: run_plotter's minimal set (get_all_vars(test=True))
with its MET pair (PuppiMET_pt, MT_ZZ) replaced by the variation's; variables without a photon value are skipped
and listed in index.md.
Outputs: <photon_dy_weights_closure/<variation>>/lowmet_validation/<seq>_dy_estimate/{flav}_{jet}/<var>{,_log}.pdf,
yields.csv, index.md.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.lowmet_dy_estimate_plots [--year 2018] [--variation pf]
[--seq an2016] [--dy estimate|mc]. --dy mc: DY MC (nominal weights without Z-pT) in the DY slot instead, outputs in lowmet_validation/dy_mc/.
"""
import argparse
import json

import numpy as np
import pandas as pd

from configs.variables.variable_lists import get_all_vars
from src.copperhead.xzz_photon_dy import photon_dy as P
from src.lib.histogram.plotting import plotDataMC_compare

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--year", default="2018")
ap.add_argument("--variation", default="pf")
ap.add_argument("--seq", default="an2016")
ap.add_argument("--dy", choices=["estimate", "mc"], default="estimate",
                help="DY slot: the photon DY estimate (default) or DY MC (comparison before the data-based estimation)")
args = ap.parse_args()

MINIMAL = get_all_vars(test=True)                                   # run_plotter --minimum_set
MET_PAIR = {"PuppiMET_pt": "met", "MT_ZZ": "mt"}                    # the minimal set's MET pair -> variation's
EXTRA = list(dict.fromkeys(["jet1_eta_nominal", "jet2_eta_nominal", "PFMET_pt", "MT_ZZ_PFMET", "PuppiMET_pt", "MT_ZZ"]))
_pcols = list(dict.fromkeys(P.PhotonDY.PHOTON_COLS + EXTRA))
P.PhotonDY.PHOTON_COLS = _pcols + [f"?{v}" for v in MINIMAL if v not in _pcols]   # optional: lepton-only columns
P.PhotonDY.DILEPTON_COLS = list(dict.fromkeys(P.PhotonDY.DILEPTON_COLS + EXTRA))
job = P.PhotonDY(args.year, variation=args.variation)
split = job.split
OUT = job.out / "lowmet_validation" / (f"{args.seq}_dy_estimate" if args.dy == "estimate" else "dy_mc")
OUT.mkdir(parents=True, exist_ok=True)
FLAVS, JETS = job.cfg["selection"]["flavours"], job.cfg["selection"]["jet_categories"]
DY_LABEL = "DY (photon estimate)" if args.dy == "estimate" else "DY MC"

# ---------------------------------------------------------------- plot settings exactly as run_plotter's plotter
with open("src/lib/histogram/plot_settings_vbfCat_MVA_input.json") as f:
    SETTINGS = json.load(f)
for s in SETTINGS.values():   # validation_plotter_unified.py: XZZ2l2nu overrides
    if "binning_xzz_linspace" in s:
        s["binning_linspace"] = s["binning_xzz_linspace"]
    if "ylabel_xzz" in s:
        s["ylabel"] = s["ylabel_xzz"]
LOWMET_BINNED_VARS = {"PuppiMET_pt", "PuppiMET_pt_raw", "PFMET_pt", "PFMET_pt_raw", "CaloMET_pt", "TrkMET_pt",
                      "DeepMETResolutionTune_pt", "DeepMETResponseTune_pt"}   # DeepMET


def plot_var(var):   # validation_plotter_unified.getPlotVar
    return var.replace("_nominal", "") if "_nominal" in var else var


def binning(var):   # the low-MET categories: MET variables on binning_lowmet_linspace
    pv = plot_var(var)
    key = "binning_lowmet_linspace" if pv in LOWMET_BINNED_VARS else "binning_linspace"
    return np.linspace(*SETTINGS[pv][key])


# ---------------------------------------------------------------- inputs
lumi = (job.cfg["subtraction"].get("lumi_fb") or {}).get(str(args.year))
frac = np.array([lumi["paths"][w[0]] / lumi["total"] for w in job.windows])
W = job.load_weights(args.seq, "data")
pdata = job.photon_data()
pdata = pdata[pdata["MET"] < split].reset_index(drop=True)
sub_groups = job.cfg["subtraction"]["groups"]
job.cfg["photon_groups"] = {g: job.cfg["photon_groups"][g] for g in sub_groups}   # only the genuine-MET MC is needed
pmc = job.photon_mc_groups()
for g, df in pmc.items():
    df["weight"] = df["weight"].to_numpy() * frac[df["photon_trigger_window"].astype(int).to_numpy()]
    pmc[g] = df[df["MET"] < split].reset_index(drop=True)
missing = [g for g in sub_groups if g not in pmc]
if missing:
    raise SystemExit(f"subtraction groups without MC: {missing}")

# variables: minimal set, MET pair -> the variation's, then only those with a photon value
want = [{"met": job.met_col, "mt": job.mt_col}[MET_PAIR[v]] if v in MET_PAIR else v for v in MINIMAL]
want = list(dict.fromkeys(want))
plotted, skipped = [], []
for v in want:
    col = pdata[v] if v in pdata else pd.Series(dtype=float)
    ok = col.notna() & (col > -900)
    (plotted if ok.any() else skipped).append(v)
if "jj_mass_nominal" in plotted:
    plotted.append("jj_mass_nominal_range2")   # run_plotter adds the second m_jj range
job.note(f"variables plotted ({len(plotted)}): {plotted}")
job.note(f"variables skipped, no photon value ({len(skipped)}): {skipped}")

groups = job.dilepton_groups()
dil = {}
for g, procs in groups.items():
    if g == "DY" and args.dy == "estimate":
        continue
    tag = "TOP" if g in ("TT", "ST") else g
    df = pd.concat([job.load_dilepton(p, g == "DATA", low_met_only=True) for p in procs], ignore_index=True)
    dil[tag] = pd.concat([dil[tag], df], ignore_index=True) if tag in dil else df
ORDER = [g for g in ["VVV", "VV", "EWK", "WJETS", "TOP"] if g in dil]   # run_plotter XZZ order, DY last
job.note(f"dilepton groups: {[(g, len(d)) for g, d in dil.items()]}; photon data (MET < {split:g}) {len(pdata)}")


def values(df, var):
    return df[var.replace("_range2", "")].to_numpy(float)


# ---------------------------------------------------------------- per category
rows = []
for flav in FLAVS:
    for jet in JETS:
        sel = {g: job.dilepton_select(df, flav, jet) for g, df in dil.items()}
        d = sel.pop("DATA")
        Wc = W[f"{flav}_{jet}"]
        g = pdata[P.jet_category(pdata, jet)]
        wg = job.apply_weights(g, Wc)
        subs = [(m := df[P.jet_category(df, jet)], job.apply_weights(m, Wc)) for df in pmc.values()]
        out = OUT / f"{flav}_{jet}"
        out.mkdir(exist_ok=True)
        y = {"flavour": flav, "jet": jet, "data": d["weight"].sum(),
             **{k: sel[k]["weight"].sum() for k in ORDER},
             "photon_weighted": wg.sum(), "genuine_MET_MC": sum(w.sum() for _, w in subs)}
        y["DY_estimate"] = y["photon_weighted"] - y["genuine_MET_MC"]
        if args.dy == "mc":
            y["DY_MC"] = sel["DY"]["weight"].sum()
        y["prediction"] = y["DY_estimate" if args.dy == "estimate" else "DY_MC"] + sum(y[k] for k in ORDER)
        y["data_over_prediction"] = y["data"] / y["prediction"]
        rows.append(y)
        for var in plotted:
            if plot_var(var) not in SETTINGS:
                job.note(f"WARNING: {var} not configured in plot settings, skipped")
                continue
            edges = binning(var)
            hd, hd2 = P.hist(values(d, var), d["weight"], edges, overflow=False)
            bkg = {}
            for k in ORDER:
                h, h2 = P.hist(values(sel[k], var), sel[k]["weight"], edges, overflow=False)
                bkg[k] = {"hist_arr": h, "hist_w2_arr": h2}
            he, he2 = P.hist(values(g, var), wg, edges, overflow=False)
            for m, w in subs:
                h, h2 = P.hist(values(m, var), w, edges, overflow=False)
                he, he2 = he - h, he2 + h2
            if args.dy == "mc":   # DY MC (nominal weights without Z-pT) in the DY slot
                he, he2 = P.hist(values(sel["DY"], var), sel["DY"]["weight"], edges, overflow=False)
            bkg[DY_LABEL] = {"hist_arr": he, "hist_w2_arr": he2}
            pv = SETTINGS[plot_var(var)]
            for log_scale, suffix in ((True, "_log"), (False, "")):
                plotDataMC_compare(edges, {"hist_arr": hd, "hist_w2_arr": hd2}, bkg, str(out / f"{var}{suffix}.pdf"),
                                   title="", x_title=pv.get("xlabel"), y_title=pv.get("ylabel"), lumi=job.lumi,
                                   status="Private Work", log_scale=log_scale, CenterOfMass=13,
                                   plot_ratio_range="default")
        job.note(f"{flav} {jet}: data {y['data']:.0f}, DY estimate {y['DY_estimate']:.0f} "
                 f"(genuine-MET MC {y['genuine_MET_MC']:.0f}), data/pred {y['data_over_prediction']:.3f}")

yields = pd.DataFrame(rows)
yields.to_csv(OUT / "yields.csv", index=False)
md = [f"# Low-MET dilepton CR, data vs non-DY MC + {DY_LABEL} ({args.year} {job.variation}, {args.seq})", "",
      f"Region: low-MET dilepton CR of the estimate ({job.met_label} < {split:g}, min $\\Delta\\phi$(jet, MET) > 0.5 on "
      f"`{job.dphi_col}`), {', '.join(FLAVS)} x {', '.join(JETS)}. Template: run_plotter.py (plotDataMC_compare).",
      f"DY estimate = weighted photon data ({args.seq} data weights) - genuine-MET MC ({', '.join(sub_groups)}), "
      f"photons with {job.met_label} < {split:g}. Non-DY MC: nominal weights without Z-pT.", "",
      f"Plotted ({len(plotted)}): " + ", ".join(f"`{v}`" for v in plotted), "",
      f"Skipped, no photon value ({len(skipped)}): " + ", ".join(f"`{v}`" for v in skipped), "",
      "## Yields", "", yields.round(3).to_markdown(index=False)]
(OUT / "index.md").write_text("\n".join(md) + "\n")
(OUT / "run.log").write_text("\n".join(job.log) + "\n")
job.note(f"outputs: {OUT}")
