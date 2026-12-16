#!/usr/bin/env python3
"""Plots after each step of the AN2016 Z+jets procedure (printed p. 29, L478-487).

  step 1  select single-photon events, categorize by jets: photon data vs photon MC per jet category
          (MC per trigger window x L_recorded(path)/L_total from brilcalc), photon pT and MET
  step 2  reweight the photon pT (and Nvtx: an2016 = Nvtx -> pT) to the dilepton sample per jet category:
          boson pT and Nvtx of the low-MET dilepton sample vs photons before / after Nvtx / after Nvtx x pT
  step 3  MET and MT of the weighted photon sample = the Z+jets model (dilepton overlay only below met_split)
  step 4  genuine-MET MC (non-gamma+jets, x L_recorded/L_total, same photon weights) subtracted from the
          weighted photon data = DY estimate
Data path: photon data, weights from dilepton data - non-DY MC. MC closure path: gamma+jets MC, weights from
DY MC, compared with DY MC (step 4 does not apply: no genuine MET in gamma+jets MC).
Per flavour x jet category, sequence stage_plots.sequence; MET = the variation's MET (photon_dy.py --variation).
Inputs: the stored weights (photon_dy weights; MC path also its closure) and subtraction.lumi_fb (brilcalc).
Outputs: <out>/stages/{data,mc}/step{1..4}_*/*.pdf, stages_summary_{data,mc}.pdf (one page per flavour x jet),
stage_yields.csv, index.md.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.stage_plots [--year 2018] [--variation pf]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.copperhead.xzz_photon_dy import photon_dy as P

ap = argparse.ArgumentParser()
ap.add_argument("--year", default="2018")
ap.add_argument("--variation", default=None)
ap.add_argument("--out", default=None, help="output directory (default: <photon_dy_weights_closure/<variation>>/stages)")
ap.add_argument("--no-ratio-steps", type=int, nargs="*", default=[],
                help="steps whose single-plot files are drawn without the lower ratio pad (e.g. 4)")
args = ap.parse_args()
job = P.PhotonDY(args.year, variation=args.variation)
C = job.cfg["stage_plots"]
SEQ = C["sequence"]
OUT = Path(args.out) if args.out else job.out / "stages"
FLAVS = job.cfg["selection"]["flavours"]
JETS = job.cfg["selection"]["jet_categories"]
SPLIT = job.split
RW = job.cfg["reweighting"]
ML = job.met_label
SPECS = {
    "MET": {**C["met"], "xlabel": f"$p_T^{{miss}}$ ({ML}) [GeV]"},
    "MT": {**C["mt"], "xlabel": f"$m_T$ ({ML}) [GeV]"},
    "boson_pt": {"edges": RW["pt_edges"], "log": True, "xlabel": "$p_T^{boson}$ [GeV]"},
    "PV_npvsGood": {"edges": list(P.edges_of(RW["nvtx_edges"])), "log": False, "xlabel": "$N_{vtx}$"},
}
log = []


def note(m):
    print(m, flush=True)
    log.append(m)


# ---------------------------------------------------------------- inputs
lumi = (job.cfg["subtraction"].get("lumi_fb") or {}).get(str(args.year))
if not lumi:
    raise SystemExit(f"subtraction.lumi_fb.{args.year} missing in configs/xzz2l2nu_photon_dy.yaml (brilcalc per photon path)")
frac = np.array([lumi["paths"][w[0]] / lumi["total"] for w in job.windows])
note("L_recorded/L_total per window: " + ", ".join(f"{w[0]} {f:.5f}" for w, f in zip(job.windows, frac)))
W_data, W_mc = job.load_weights(SEQ, "data"), job.load_weights(SEQ, "mc")

pdata = job.photon_data()
pmc = job.photon_mc_groups()                                  # nominal MC weights (xsec x L x SFs)
for g, df in pmc.items():
    df["weight"] = df["weight"].to_numpy() * frac[df["photon_trigger_window"].astype(int).to_numpy()]
sub_groups = job.cfg["subtraction"]["groups"]
missing = [g for g in sub_groups if g not in pmc]
if missing:
    raise SystemExit(f"subtraction groups without MC: {missing}")
gj_label = [g for g in pmc if g not in sub_groups]
zsides = job.low_met_z_sides()                                # dilepton data - non-DY MC, MET < split (blinded)
gmc = pd.concat([job.load_photon(p, bare=True) for p in P.processes(job.pbase, job.cfg["photon_closure_mc_prefix"])], ignore_index=True)
dy = pd.concat([job.load_dilepton(p, False, low_met_only=False, bare=True)
                for p in job.dilepton_groups()[job.cfg["dilepton_closure_mc_group"]]], ignore_index=True)
zmc = {(f, j): job.dilepton_select(dy, f, j, closure=True) for f in FLAVS for j in JETS}
note(f"photon data {len(pdata)}, photon MC groups {[f'{g}: {len(d)}' for g, d in pmc.items()]}, gamma+jets MC (bare) {len(gmc)}")


def only(W, step):
    """Weights with only the listed factors (the others set to 1)."""
    if "composite" in W:   # inclusive = per-category weights (photon_dy.combine_inclusive)
        return {"composite": {j: only(Wj, step) for j, Wj in W["composite"].items()}}
    V = {**W}
    if "nvtx" not in step:
        V["nvtx_pol1"] = {**W["nvtx_pol1"], "a": 1.0, "b": 0.0}
    if "pt" not in step:
        V["pt_weights"] = [1.0] * len(W["pt_weights"])
    if "abseta" not in step:
        V["abseta_weights"] = [1.0] * len(W["abseta_weights"])
    return V


# ---------------------------------------------------------------- drawing
plt, hep = P.cms_style()
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

COL = {"Z": "#a0a0a0", "before": "#e42536", "nvtx": "#f89c20", "full": "black", "est": "#3f90da"}


def panel(ax, rax, spec, ref, lines, stack=None, ratio_ref=None, blind=None, title="", data=True, ratio_label=None,
          ratio_range=None):
    """ref: (label, h, e2) drawn filled (or None); lines: [(label, h, e2, color, style[, in_ratio])];
    stack: [(label, h)] filled stack; ratio of each line to ratio_ref (h, e2) (default ref); blind: x above which
    the reference has no data (blinded)."""
    edges = P.edges_of(spec)
    w = np.diff(edges) if spec.get("density") else np.ones(len(edges) - 1)
    if stack:
        hep.histplot([h / w for _, h in stack], bins=edges, histtype="fill", stack=True, label=[l for l, _ in stack], ax=ax, alpha=0.85)
    if ref is not None:
        ax.stairs(ref[1] / w, edges, fill=True, color=COL["Z"], alpha=0.6, label=ref[0])
    for lab, h, e2, c, st, *_ in lines:
        if st == "points":
            hep.histplot(h / w, bins=edges, yerr=np.sqrt(np.abs(e2)) / w, histtype="errorbar", color=c, ax=ax, markersize=3, label=lab)
        else:
            ax.stairs(h / w, edges, color=c, ls=st, lw=1.6, label=lab)
    if spec.get("log"):
        ax.set_yscale("log")
        allv = np.concatenate([x[1] / w for x in lines] + ([ref[1] / w] if ref is not None else []))
        pos = allv[allv > 0]
        if len(pos):
            ax.set_ylim(pos.min() * 0.3, pos.max() * 80)
    if blind is not None:
        ax.axvspan(blind, edges[-1], color="#cccccc", alpha=0.25, lw=0)
    ax.set_ylabel("Events / GeV" if spec.get("density") else "Events / bin")
    ax.legend(fontsize=8, loc="upper right", title=title, title_fontsize=8)
    hep.cms.label(data=data, loc=0, text="Private Work", com=13, lumi=job.lumi if data else None, ax=ax, fontsize=10)
    rr = ratio_ref if ratio_ref is not None else (ref[1], ref[2]) if ref is not None else None
    if rr is not None:
        den_lab = ref[0] if ratio_ref is None and ref is not None else "ref"
        mask = edges[:-1] >= blind if blind is not None else None
        first = True
        for lab, h, e2, c, st, *flag in lines:
            if flag and not flag[0]:
                continue
            # run_plotter ratio errors: line and reference stat. in quadrature, band and legend once
            P.ratio_pad(rax, edges, h, e2, rr[0], rr[1], "line", den_lab, color=c, band=first, legend=first,
                        mask=mask, markersize=2)
            first = False
        rax.axhline(1, color="gray", ls="--")
    rax.set_ylim(*(ratio_range or C["ratio_range"]))
    rax.set_xlim(edges[0], edges[-1])
    rax.set_ylabel(ratio_label or "ratio", fontsize=9)
    rax.set_xlabel(spec["xlabel"], fontsize=10)


def draw(fn, path, page_axes=None, no_ratio=False):
    """Draw one panel into its own file, and into a summary page cell if given. no_ratio: the file gets only the upper
    pad (the ratio is drawn into a throw-away axis; its x label and range are moved to the upper pad)."""
    if no_ratio:
        fig, ax = plt.subplots(figsize=(7, 5))
        scratch_fig, rax = plt.subplots()
        fn(ax, rax)
        ax.set_xlim(rax.get_xlim())
        ax.set_xlabel(rax.get_xlabel(), fontsize=10)
        plt.close(scratch_fig)
        fig.subplots_adjust(bottom=0.13)  # room for the x label, which the ratio pad used to carry
    else:
        fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]}, sharex=True, figsize=(7, 6.5))
        fig.subplots_adjust(hspace=0.06)
        fn(ax, rax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    if page_axes is not None:
        fn(*page_axes)


def page():
    fig = plt.figure(figsize=(16, 30))
    outer = fig.add_gridspec(4, 2, hspace=0.32, wspace=0.25)
    cells = []
    for r in range(4):
        row = []
        for c in range(2):
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
            ax = fig.add_subplot(inner[0]); rax = fig.add_subplot(inner[1], sharex=ax)
            plt.setp(ax.get_xticklabels(), visible=False)
            row.append((ax, rax))
        cells.append(row)
    return fig, cells


def H(df, var, w, spec):
    return P.hist(df[var], w, P.edges_of(spec))


# ---------------------------------------------------------------- data path
rows = []
OUT.mkdir(parents=True, exist_ok=True)
pdf_data = PdfPages(OUT / "stages_summary_data.pdf")
pdf_mc = PdfPages(OUT / "stages_summary_mc.pdf")
STEP_DIRS = {1: "step1_selection", 2: "step2_reweighting", 3: "step3_model", 4: "step4_subtraction"}
for flav in FLAVS:
    for jet in JETS:
        tag = f"{flav}_{jet}"
        JL = job.jet_label(jet)
        W = W_data[tag]
        g = pdata[P.jet_category(pdata, jet)]
        z = zsides[(flav, jet)]
        zd, zn = z[z["group"] == "DATA"], z[z["group"] != "DATA"]
        mcs = {lab: df[P.jet_category(df, jet)] for lab, df in pmc.items()}
        fig, cells = page()
        fig.suptitle(f"Data path, {flav}, {JL}: AN2016 steps 1-4 ({SEQ} weights; MET = {ML})", fontsize=16, y=0.995)
        d = OUT / "data"
        # ---- step 1: photon data vs photon MC (prescale via brilcalc), photon pT and MET
        for c_, var in enumerate(("boson_pt", "MET")):
            spec = SPECS[var] if var == "boson_pt" else {**SPECS["MET"]}
            hd, hd2 = H(g, var, g["weight"], spec)
            stack = [(lab, H(m, var, m["weight"], spec)[0]) for lab, m in mcs.items()]
            tot = sum(h for _, h in stack)
            tot2 = sum(H(m, var, m["weight"], spec)[1] for m in mcs.values())
            fn = lambda ax, rax, spec=spec, hd=hd, hd2=hd2, stack=stack, tot=tot, tot2=tot2: panel(
                ax, rax, spec, None, [("photon data", hd, hd2, "black", "points")], stack=stack, ratio_ref=(tot, tot2),
                title=f"step 1: photon CR, {JL}\nMC x L$_{{rec}}$(path)/L (brilcalc)", ratio_label="data / MC", ratio_range=(0, 4))
            draw(fn, d / STEP_DIRS[1] / f"{tag}_{var}.pdf", cells[0][c_])
            if var == "MET":
                rows.append({"path": "data", "flavour": flav, "jet": jet, "step": 1, "photon_data": hd.sum(), "photon_mc": tot.sum(),
                             "data_over_mc": hd.sum() / tot.sum()})
        # ---- step 2: boson pT and Nvtx, low-MET dilepton (data - non-DY MC) vs photons before / after Nvtx / after Nvtx x pT
        glow = g[g["MET"] < SPLIT]
        for c_, var in enumerate(("boson_pt", "PV_npvsGood")):
            spec = SPECS[var]
            hz, ez = H(z, var, z["weight"], spec)
            ls = []
            for lab, st, col, sty in (("photons, before", (), COL["before"], ":"), ("after Nvtx", ("nvtx",), COL["nvtx"], "--"),
                                      ("after Nvtx x pT", ("nvtx", "pt"), COL["full"], "points")):
                h, e2 = H(glow, var, job.apply_weights(glow, only(W, st)), spec)
                if var == "PV_npvsGood" or st != ("nvtx", "pt"):   # shapes: unit-normalized to the Z total
                    s = hz.sum() / h.sum() if h.sum() else 0.0
                    h, e2 = h * s, e2 * s * s
                ls.append((lab, h, e2, col, sty))
            fn = lambda ax, rax, spec=spec, hz=hz, ez=ez, ls=ls: panel(
                ax, rax, spec, (f"Z ({flav}): data $-$ non-DY MC", hz, ez), ls, title=f"step 2: MET < {SPLIT:g}, {JL}\n"
                "before / after Nvtx: shapes (scaled to Z)", ratio_label=r"$\gamma$ / Z", ratio_range=(0, 3) if var == "boson_pt" else None)
            draw(fn, d / STEP_DIRS[2] / f"{tag}_{var}.pdf", cells[1][c_])
        wg = job.apply_weights(g, W)
        # ---- step 3: weighted photon MET / MT = Z+jets model; dilepton data - non-DY MC only below the split
        for c_, var in enumerate(("MET", "MT")):
            spec = SPECS[var]
            hg, eg = H(g, var, wg, spec)
            lo = (g["MET"] < SPLIT).to_numpy()
            hgl, egl = H(g[lo], var, wg[lo], spec)
            hz, ez = H(z, var, z["weight"], spec)
            fn = lambda ax, rax, spec=spec, hg=hg, eg=eg, hgl=hgl, egl=egl, hz=hz, ez=ez, var=var: panel(
                ax, rax, spec, (f"Z ({flav}): data $-$ non-DY MC, MET < {SPLIT:g}", hz, ez),
                [(r"weighted $\gamma$ data, all MET (Z+jets model)", hg, eg, "black", "points", False),
                 (f"weighted $\\gamma$ data, MET < {SPLIT:g}", hgl, egl, COL["est"], "--", True)],
                blind=SPLIT if var == "MET" else None,
                title=f"step 3: {JL}; dilepton data blinded\nabove MET {SPLIT:g}; ratio: MET < {SPLIT:g} only", ratio_label=r"$\gamma$ / Z")
            draw(fn, d / STEP_DIRS[3] / f"{tag}_{var}.pdf", cells[2][c_])
        # ---- step 4: genuine-MET MC (same weights) subtracted
        for c_, var in enumerate(("MET", "MT")):
            spec = SPECS[var]
            hg, eg = H(g, var, wg, spec)
            stack, hs, es = [], np.zeros_like(hg), np.zeros_like(hg)
            for lab in sub_groups:
                m = mcs[lab]
                h, e2 = H(m, var, job.apply_weights(m, W), spec)
                stack.append((lab, h)); hs += h; es += e2
            est, est2 = hg - hs, eg + es
            fn = lambda ax, rax, spec=spec, hg=hg, eg=eg, est=est, est2=est2, stack=stack: panel(
                ax, rax, spec, None, [(r"weighted $\gamma$ data", hg, eg, "black", "points"),
                                      ("DY estimate = data $-$ genuine-MET MC", est, est2, COL["est"], "-")],
                stack=stack, ratio_ref=(hg, np.zeros_like(hg)), title=f"step 4: {JL}\ngenuine-MET MC x L$_{{rec}}$/L x same weights",
                ratio_label="/ weighted data")
            draw(fn, d / STEP_DIRS[4] / f"{tag}_{var}.pdf", cells[3][c_], no_ratio=4 in args.no_ratio_steps)
            if var == "MET":
                hi = P.edges_of(spec)[:-1] >= SPLIT
                rows.append({"path": "data", "flavour": flav, "jet": jet, "step": 4, "weighted_photon": hg.sum(), "genuine_mc": hs.sum(),
                             "estimate": est.sum(), "genuine_frac": hs.sum() / hg.sum(),
                             "weighted_photon_highMET": hg[hi].sum(), "genuine_mc_highMET": hs[hi].sum(),
                             "estimate_highMET": est[hi].sum(), "genuine_frac_highMET": hs[hi].sum() / hg[hi].sum() if hg[hi].sum() else np.nan})
        pdf_data.savefig(fig); plt.close(fig)

        # ================= MC closure path
        Wm = W_mc[tag]
        gm = gmc[P.jet_category(gmc, jet)]
        zm = zmc[(flav, jet)]
        fig, cells = page()
        fig.suptitle(f"MC closure path, {flav}, {JL}: AN2016 steps 1-3 ({SEQ} MC weights; MET = {ML}); step 4 n/a", fontsize=16, y=0.995)
        d = OUT / "mc"
        for c_, var in enumerate(("boson_pt", "MET")):      # step 1: gamma+jets MC vs DY MC, bare weights
            spec = SPECS[var]
            hz, ez = H(zm, var, zm["weight"], spec)
            hg, eg = H(gm, var, gm["weight"], spec)
            s = hz.sum() / hg.sum()
            fn = lambda ax, rax, spec=spec, hz=hz, ez=ez, hg=hg, eg=eg, s=s: panel(
                ax, rax, spec, (f"DY MC ({flav})", hz, ez), [(r"$\gamma$+jets MC (scaled to DY)", hg * s, eg * s * s, "black", "points")],
                title=f"step 1 (MC): {JL}, bare weights", data=False, ratio_label=r"$\gamma$ / Z")
            draw(fn, d / STEP_DIRS[1] / f"{tag}_{var}.pdf", cells[0][c_])
        gml = gm[gm["MET"] < SPLIT]
        zml = zm[zm["MET"] < SPLIT]
        for c_, var in enumerate(("boson_pt", "PV_npvsGood")):  # step 2
            spec = SPECS[var]
            hz, ez = H(zml, var, zml["weight"], spec)
            ls = []
            for lab, st, col, sty in (("photons, before", (), COL["before"], ":"), ("after Nvtx", ("nvtx",), COL["nvtx"], "--"),
                                      ("after Nvtx x pT", ("nvtx", "pt"), COL["full"], "points")):
                h, e2 = H(gml, var, job.apply_weights(gml, only(Wm, st)), spec)
                if var == "PV_npvsGood" or st != ("nvtx", "pt"):
                    sc = hz.sum() / h.sum() if h.sum() else 0.0
                    h, e2 = h * sc, e2 * sc * sc
                ls.append((lab, h, e2, col, sty))
            fn = lambda ax, rax, spec=spec, hz=hz, ez=ez, ls=ls: panel(
                ax, rax, spec, (f"DY MC ({flav})", hz, ez), ls, title=f"step 2 (MC): MET < {SPLIT:g}, {JL}", data=False,
                ratio_label=r"$\gamma$ / Z", ratio_range=(0, 3) if var == "boson_pt" else None)
            draw(fn, d / STEP_DIRS[2] / f"{tag}_{var}.pdf", cells[1][c_])
        wgm = job.apply_weights(gm, Wm)
        for c_, var in enumerate(("MET", "MT")):            # step 3: closure
            spec = SPECS[var]
            hz, ez = H(zm, var, zm["weight"], spec)
            hg, eg = H(gm, var, wgm, spec)
            fn = lambda ax, rax, spec=spec, hz=hz, ez=ez, hg=hg, eg=eg: panel(
                ax, rax, spec, (f"DY MC ({flav})", hz, ez), [(r"weighted $\gamma$+jets MC", hg, eg, "black", "points")],
                title=f"step 3 (MC closure): {JL}", data=False, ratio_label=r"$\gamma$ / Z")
            draw(fn, d / STEP_DIRS[3] / f"{tag}_{var}.pdf", cells[2][c_])
            if var == "MET":
                hi = P.edges_of(spec)[:-1] >= SPLIT
                rows.append({"path": "mc", "flavour": flav, "jet": jet, "step": 3, "N_Z": hz.sum(), "N_gamma": hg.sum(),
                             "gZ_highMET": hg[hi].sum() / hz[hi].sum() if hz[hi].sum() else np.nan})
        for c_ in range(2):
            ax, rax = cells[3][c_]
            ax.text(0.5, 0.5, "step 4 does not apply to the MC closure:\nno genuine MET in $\\gamma$+jets MC", ha="center", va="center",
                    transform=ax.transAxes, fontsize=13)
            ax.set_axis_off(); rax.set_axis_off()
        pdf_mc.savefig(fig); plt.close(fig)
        note(f"done {tag}")
pdf_data.close(); pdf_mc.close()

# ---------------------------------------------------------------- yields, checks, index
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "stage_yields.csv", index=False)
with pd.option_context("display.width", 250):
    note(tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
ref = pd.read_csv(job.out / "closure" / SEQ / "closure_summary.csv").query("variable == 'MET'")
bad = 0
for _, r in tab[tab["path"] == "mc"].iterrows():
    q = ref[(ref["jet"] == r["jet"]) & (ref["flavour"] == r["flavour"])].iloc[0]
    for a in ("N_Z", "N_gamma"):
        ok = abs(r[a] - q[a]) <= 1e-6 * max(1.0, abs(q[a]))
        bad += not ok
        if not ok:
            note(f"CHECK MISMATCH mc {r['flavour']} {r['jet']} {a}: {r[a]:.6g} vs closure {q[a]:.6g}")
note(f"check: MC closure-path totals vs closure/{SEQ}/closure_summary.csv: {'OK' if not bad else f'{bad} mismatches'}")
(OUT / "index.md").write_text(
    f"# Plots after each AN2016 step ({args.year}, {job.variation})\n\n"
    "AN2016 Z+jets procedure (printed p. 29, L478-487). "
    f"Sequence {SEQ} ({' -> '.join(job.sequences[SEQ])}); MET = {job.met_col} ({ML}); min Δφ(jet, MET) column `{job.dphi_col}`; "
    f"dilepton data only at {job.blind_col} < {SPLIT:g}.\n\n"
    "| step | AN2016 text | data path (`data/`) | MC closure path (`mc/`) |\n|---|---|---|---|\n"
    "| 1 | select single-photon events, categorize by jets | photon data vs photon MC per jet category, photon pT and MET; MC per trigger window × L_rec(path)/L (brilcalc) | γ+jets MC vs DY MC (bare, γ scaled to DY), pT and MET |\n"
    "| 2 | reweight photon pT to the dilepton pT per jet bin | boson pT and Nvtx at MET < split: dilepton data − non-DY MC vs photons before / after Nvtx / after Nvtx×pT | same with DY MC and γ+jets MC |\n"
    "| 3 | MET and MT of the weighted photons = Z+jets model | weighted photon data MET / MT, dilepton data − non-DY MC overlaid below the blinding cut | closure: weighted γ+jets MC vs DY MC |\n"
    "| 4 | subtract genuine-MET contamination with MC | weighted photon data, genuine-MET MC (Zγ→ννγ, Wγ, W+jets e→γ, tγ/tt̄γ) × L_rec/L × same weights, DY estimate = difference | n/a |\n\n"
    "Files: `stages_summary_data.pdf`, `stages_summary_mc.pdf` (one page per flavour × jet category, steps as rows), "
    "`data|mc/step*/<flavour>_<jet>_<variable>.pdf`, `stage_yields.csv`.\n\n"
    "L_rec/L per window: " + ", ".join(f"{w[0]} {f:.5f}" for w, f in zip(job.windows, frac)) + "\n\n## Log\n\n```\n" + "\n".join(log) + "\n```\n")
if bad:
    raise SystemExit(f"{bad} check mismatches")
