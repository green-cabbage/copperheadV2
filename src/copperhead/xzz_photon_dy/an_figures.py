#!/usr/bin/env python3
"""Reproductions of the AN data-estimation figures.

AN2016-325 Figs 19-34 and 42, AN2020-067 Figs 17, 23, 24 and 26 (>= 2 jets, AN2020 axes) plus Fig 18 /
Table 20 equivalents from our photon CR, laid out as in the ANs and drawn
in our style, with ONE reweighting sequence (an_figures.sequence in configs/xzz2l2nu_photon_dy.yaml).
Selections, loaders and weights are those of photon_dy.py, so the numbers equal its own outputs
(checked in verification.md; needs photon_dy weights, closure and lowmet, and plots in the puppi variation). Dilepton data are only read below met_split (blinded
above); no genuine-MET subtraction (its size is shown by AN2016 Figs 25-27).
Outputs: <photon_dy_weights_closure/<variation>>/an_figures/{AN2016,AN2020}/Fig<N>_<name>.{pdf,png}, index.md,
verification.md.
MET / MT / min dphi / dphi(Z, MET) are the columns of the --variation (photon_dy.py); file names use the generic MET / MT.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.an_figures [--year 2018] [--variation pf] [--an 2016|2020|all]
"""
import argparse

import numpy as np
import pandas as pd

from src.copperhead.xzz_photon_dy import photon_dy as P

ap = argparse.ArgumentParser()
ap.add_argument("--year", default="2018")
ap.add_argument("--variation", default=None)
ap.add_argument("--an", default="all", choices=["2016", "2020", "all"])
args = ap.parse_args()
job = P.PhotonDY(args.year, variation=args.variation)
DPHIZ = job.cfg["met_variations"][job.variation]["dphi_z"]
# columns needed here beyond photon_dy.py's (instance lists: the variation decides the dphi(Z, MET) column)
EXTRA_COLS = [DPHIZ, "jet1_eta_nominal", "jet2_eta_nominal"]
job.PHOTON_COLS = P.PhotonDY.PHOTON_COLS + EXTRA_COLS
job.DILEPTON_COLS = P.PhotonDY.DILEPTON_COLS + EXTRA_COLS
F = job.cfg["an_figures"]
SEQ = F["sequence"]
split = job.split
OUT = job.out / "an_figures"
for sub in ("AN2016", "AN2020"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
WD, WM = job.load_weights(SEQ, "data"), job.load_weights(SEQ, "mc")
FLAVS = job.cfg["selection"]["flavours"]
JETS3 = ["njet0", "njet1", "vbf"]
FLAV_LABEL = {"mumu": r"$\mu\mu$", "ee": "ee"}
JET_LABEL = {"njet0": "0 jets", "njet1": r"$\geq$1 jet (non-VBF)", "vbf": "VBF", "inclusive": "jet-inclusive",
             "geq2j": r"$\geq$2 jets"}
RATIO_DATA = job.cfg["control_plots"]["ratio_range"]
RATIO_CLOSURE = job.cfg["closure"]["ratio_range"]
REPRO = "reproduction, {seq} weights, {met}".format(seq=SEQ, met=job.met_label)
checks, made = [], []

plt, hep = P.cms_style()
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11})
PALETTE = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd", "#92dadd", "#b9ac70", "#717581", "#a96b59",
           "#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
# fixed colours for the main processes so they never repeat across figures
_colors = {"DY": "#3f90da", r"Instr. MET ($\gamma$ data)": "#b9ac70", "Instr. MET": "#e42536", "Genuine MET": "#5790fc"}


def color(label):
    return _colors.setdefault(label, PALETTE[len(_colors) % len(PALETTE)])


def spec_of(key):
    """Figure binning spec: an_figures.<key>, or a reweighting/closure spec."""
    if key in F:
        return F[key]
    rw = job.cfg["reweighting"]
    return {"nvtx": {**rw["nvtx_edges"], "log": False, "xlabel": "$N_{vtx}$"},
            "pt": {"edges": rw["pt_edges"], "log": True, "xlabel": "$p_T^{boson}$ [GeV]"}}[key]


VAR = {"met_lowmet": "MET", "mt_lowmet": "MT", "min_dphi": job.dphi_col,
       "dphi_z_met": DPHIZ, "boson_eta": "boson_eta", "jet_eta": "jet_eta",
       "jj_deta": "jj_dEta_nominal", "jj_mass": "jj_mass_nominal", "nvtx": "PV_npvsGood", "pt": "boson_pt"}


def values(df, w, var):
    """(values, weights) of a variable; jet_eta fills both leading jets."""
    w = np.asarray(w, dtype=float)
    if var == "jet_eta":
        return np.concatenate([df["jet1_eta_nominal"].to_numpy(float), df["jet2_eta_nominal"].to_numpy(float)]), np.concatenate([w, w])
    return df[var].to_numpy(float), w


def grid(nrows, ncols, comp=False, ratio=True, size=(6.2, 5.6)):
    heights = [3, 1, 1] if comp else ([3, 1] if ratio else [1])
    fig = plt.figure(figsize=(size[0] * ncols, (size[1] + (1.0 if comp else 0)) * nrows))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.32, wspace=0.28)
    axes = [[None] * ncols for _ in range(nrows)]
    for i in range(nrows):
        for j in range(ncols):
            inner = outer[i, j].subgridspec(len(heights), 1, height_ratios=heights, hspace=0.06)
            first = fig.add_subplot(inner[0])
            axs = [first] + [fig.add_subplot(inner[k], sharex=first) for k in range(1, len(heights))]
            for a in axs[:-1]:
                plt.setp(a.get_xticklabels(), visible=False)
            axes[i][j] = axs
    return fig, axes


def cms(ax, data=True, text=None):
    hep.cms.label(data=data, loc=0, text="Private Work",  # mplhep adds "Simulation" itself when data=False
                  com=13, lumi=job.lumi if data else None, ax=ax, fontsize=12)
    if text:
        ax.text(0.03, 0.96, text, transform=ax.transAxes, va="top", fontsize=10)


def density_of(spec, edges):
    """Bin widths for spec per_gev / per_unit (AN2020 'Events / GeV'), else ones; and the y-axis label."""
    if spec.get("per_gev") or spec.get("per_unit"):
        return np.diff(edges), "Events / GeV" if spec.get("per_gev") else "Events / unit"
    return np.ones(len(edges) - 1), "Events / bin"


def logx(axs, ticks=None):
    """AN2020 log-x axes: plain-number tick labels (at ticks, as on the AN figures) on the bottom pad, none above."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    axs[0].set_xscale("log")
    for a in axs[:-1]:
        a.tick_params(axis="x", which="both", labelbottom=False)
    axs[-1].xaxis.set_major_formatter(ScalarFormatter())
    axs[-1].xaxis.set_minor_formatter(NullFormatter())
    if ticks:
        axs[-1].set_xticks(ticks)
        axs[-1].set_xticklabels([f"{t:g}" for t in ticks])


def stack_panel(axs, spec, var, data, comps, text, ratio_label="Data / pred.", blinded=False, ratio_range=None):
    """data (df, w) vs stacked comps {label: (df, w)}; optional composition pad (3 axes)."""
    edges = P.edges_of(spec)
    wid, ylab = density_of(spec, edges)
    ax, rax = axs[0], axs[-1]
    hs, labs = [], []
    tot, tot2 = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for lab, (df, w) in comps.items():
        h, h2 = P.hist(*values(df, w, var), edges)
        hs.append(h); labs.append(lab); tot += h; tot2 += h2
    order = list(np.argsort([h.sum() for h in hs]))
    hep.histplot([hs[i] / wid for i in order], bins=edges, histtype="fill", stack=True, label=[labs[i] for i in order],
                 color=[color(labs[i]) for i in order], ax=ax)
    hd, hd2 = P.hist(*values(data[0], data[1], var), edges)
    hep.histplot(hd / wid, bins=edges, yerr=np.sqrt(hd2) / wid, histtype="errorbar", color="black", label="Data", ax=ax)
    top = max((hd / wid).max(), (tot / wid).max())
    if spec.get("log"):
        low = (tot / wid)[tot > 0].min(initial=1)
        ax.set_yscale("log"); ax.set_ylim(max(0.1 if ylab == "Events / bin" else 1e-4, 0.5 * low), 300 * top)
    else:
        ax.set_ylim(0, 1.8 * top)
    if spec.get("logx"):
        logx(axs, spec.get("xticks"))
    ax.set_ylabel(ylab)
    ax.legend(fontsize=9, ncol=2, loc="upper right")
    cms(ax, text=text + (f"\n$p_T^{{miss}}$ > {split:g}: blinded" if blinded else ""))
    if len(axs) == 3:  # composition pad
        frac = [np.divide(hs[i], tot, out=np.zeros_like(tot), where=tot > 0) for i in order]
        hep.histplot(frac, bins=edges, histtype="fill", stack=True, color=[color(labs[i]) for i in order], ax=axs[1])
        axs[1].set_ylim(0, 1); axs[1].set_ylabel("Fraction", fontsize=10)
    P.ratio_pad(rax, edges, hd, hd2, tot, tot2, "Data", "pred.")
    rax.axhline(1, color="gray", ls="--"); rax.set_ylim(*(ratio_range or RATIO_DATA)); rax.set_xlim(edges[0], edges[-1])
    rax.set_ylabel(ratio_label, fontsize=10); rax.set_xlabel(spec["xlabel"])
    return {"data": float(hd.sum()), "pred": float(tot.sum()), "hd": hd, "tot": tot, "edges": edges,
            "comps": {labs[i]: hs[i] for i in range(len(hs))}}


def overlay_panel(axs, spec, var, ref, test, labels, text, normalize=False, ratio_label=r"$\gamma$ / Z",
                  ref_color="0.65", data=True, chi2ks=False, ratio_range=None):
    """ref (df, w) as filled histogram vs test (df, w) as points; ratio test/ref."""
    edges = P.edges_of(spec)
    wid, ylab = density_of(spec, edges)
    ax, rax = axs[0], axs[-1]
    hz, ez = P.hist(*values(ref[0], ref[1], var), edges)
    hg, eg = P.hist(*values(test[0], test[1], var), edges)
    if normalize:
        sz, sg = hz.sum(), hg.sum()
        hz, ez, hg, eg = hz / sz, ez / sz ** 2, hg / sg, eg / sg ** 2
    hep.histplot(hz / wid, bins=edges, histtype="fill", color=ref_color, label=labels[0], ax=ax)
    hep.histplot(hg / wid, bins=edges, yerr=np.sqrt(np.abs(eg)) / wid, histtype="errorbar", color="black", label=labels[1], ax=ax)
    if spec.get("log"):
        ax.set_yscale("log"); ax.set_ylim(max(1e-6, 0.3 * (hz / wid)[hz > 0].min(initial=1)), 300 * max((hz / wid).max(), (hg / wid).max()))
    else:
        ax.set_ylim(0, 1.8 * max((hz / wid).max(), (hg / wid).max()))
    if spec.get("logx"):
        logx(axs, spec.get("xticks"))
    ax.set_ylabel("Unit-normalized" if normalize else ylab)
    txt = text
    if chi2ks:
        c2, nd = P.chi2_ndof(hz, ez, hg, eg)
        d, p = P.ks_test(*values(ref[0], ref[1], var), *values(test[0], test[1], var))
        txt += f"\n$\\chi^2$/ndof = {c2:.0f}/{nd}, K-S D = {d:.3f}"
    ax.legend(fontsize=9, loc="upper right")
    cms(ax, data=data, text=txt)
    P.ratio_pad(rax, edges, hg, eg, hz, ez, labels[1], labels[0])
    rax.axhline(1, color="gray", ls="--"); rax.set_ylim(*(ratio_range or RATIO_CLOSURE)); rax.set_xlim(edges[0], edges[-1])
    rax.set_ylabel(ratio_label, fontsize=10); rax.set_xlabel(spec["xlabel"])
    return hz, hg, edges


def save(fig, sub, name):
    fig.savefig(OUT / sub / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / sub / f"{name}.png", dpi=60, bbox_inches="tight")
    plt.close(fig)
    made.append(f"{sub}/{name}")
    job.note(f"wrote {sub}/{name}")


# ================================================================ inputs (loaded once)
pdata = job.photon_data()
pmc = job.photon_mc_groups()
k, _ = job.window_scale_factors(pdata, pmc)
for df in [pdata, *pmc.values()]:
    df["boson_eta"] = df["photon_eta"]
    df["balance"] = df["MET"] / df["boson_pt"]
pdata_low = pdata[pdata["MET"] < split]
pmc_k = {g: df.assign(weight=df["weight"].to_numpy() * k[df["photon_trigger_window"].to_numpy()]) for g, df in pmc.items()}
instr_label = next(lab for lab, pre in job.cfg["photon_groups"].items() if job.cfg["photon_closure_mc_prefix"] in pre)
zs = job.low_met_z_sides()          # (flav, jet) -> dilepton data + non-DY MC (MC weights negated), MET < split
for z in zs.values():
    z["boson_eta"] = z["dilepton_eta"]
    z["balance"] = z["MET"] / z["boson_pt"]
assert all(z.loc[z["group"] == "DATA", job.blind_col].max() < split for z in zs.values()), "dilepton data above the MET split"
NONDY = [g for g in job.dilepton_groups() if g not in ("DATA", "DY")]


def photon_pred(flav, jet, sel=None):
    """Low-MET photon data in a jet category with the data weights of (flav, jet)."""
    g = pdata_low[P.jet_category(pdata_low, jet)]
    w = job.apply_weights(g, WD[f"{flav}_{jet}"])
    if sel is not None:
        m = sel(g).to_numpy()
        g, w = g[m], w[m]
    return g, w


def dilepton_vs_pred(flav, jet, sel=None):
    """(data, comps) for a low-MET dilepton data vs prediction panel."""
    z = zs[(flav, jet)]
    if sel is not None:
        z = z[sel(z).to_numpy()]
    data = z[z["group"] == "DATA"]
    comps = {g: (z[z["group"] == g], -z.loc[z["group"] == g, "weight"]) for g in NONDY}
    comps[r"Instr. MET ($\gamma$ data)"] = photon_pred(flav, jet, sel)
    return (data, data["weight"]), comps


# ================================================================ AN2016
if args.an in ("2016", "all"):
    # ---- Figs 19-22: MC closure per jet category, flavour-combined
    gmc = pd.concat([job.load_photon(p, bare=True) for p in P.processes(job.pbase, job.cfg["photon_closure_mc_prefix"])], ignore_index=True)
    gmc["balance"] = gmc["MET"] / gmc["boson_pt"]
    dy = pd.concat([job.load_dilepton(p, False, low_met_only=False, bare=True)
                    for p in job.dilepton_groups()[job.cfg["dilepton_closure_mc_group"]]], ignore_index=True)
    dy["balance"] = dy["MET"] / dy["boson_pt"]
    clos = {}
    for jet in JETS3 + ["inclusive"]:
        gs, zz = [], []
        for flav in FLAVS:
            g = gmc[P.jet_category(gmc, jet)].copy()
            g["w"] = job.apply_weights(g, WM[f"{flav}_{jet}"])
            gs.append(g)
            z = job.dilepton_select(dy, flav, jet, closure=True)
            zz.append(z.assign(w=z["weight"]))
        clos[jet] = (pd.concat(zz, ignore_index=True), pd.concat(gs, ignore_index=True))
    csum = pd.read_csv(job.out / "closure" / SEQ / "closure_summary.csv")
    for num, key, var in zip((19, 20, 21, 22), ("MET", "MT", "balance", "min_delta_phi_jet_MET"), ("MET", "MT", "balance", job.dphi_col)):
        spec = job.cfg["closure"]["variables"][key]
        fig, axes = grid(1, 3)
        for j, jet in enumerate(JETS3):
            z, g = clos[jet]
            overlay_panel(axes[0][j], spec, var, (z, z["w"]), (g, g["w"]), ("DY MC", r"reweighted $\gamma$+jets MC"),
                          f"[{JET_LABEL[jet]}] $\\mu\\mu$+ee, MC closure\n{REPRO}", data=False, chi2ks=True,
                          ratio_label="bias ($\\gamma$ / Z)")
            if var == "MET":
                mine = g.loc[g["MET"] >= split, "w"].sum() / z.loc[z["MET"] >= split, "w"].sum()
                row = csum[(csum["jet"] == jet) & (csum["flavour"] == "+".join(FLAVS)) & (csum["variable"] == var)].iloc[0]
                ref = row["N_gamma_highMET"] / row["N_Z_highMET"]
                checks.append(("AN2016 Fig 19", f"closure gamma/Z at MET > {split:g}, {jet}", mine, ref))
        save(fig, "AN2016", f"Fig{num}_closure_{key}")

    # ---- Fig 23: pT spectra ee, mumu, gamma per jet category (unit-normalized, MET < split)
    fig, axes = grid(1, 3, ratio=False)
    pe = P.edges_of(spec_of("pt"))
    for j, jet in enumerate(JETS3):
        ax = axes[0][j][0]
        for flav, col in (("ee", "#e42536"), ("mumu", "#5790fc")):
            z = zs[(flav, jet)]
            h, _ = P.hist(z["boson_pt"], z["weight"], pe)
            ax.stairs(h / h.sum(), pe, color=col, lw=2, label=f"Z ({FLAV_LABEL[flav]}): data $-$ non-DY MC")
        g = pdata_low[P.jet_category(pdata_low, jet)]
        h, _ = P.hist(g["boson_pt"], g["weight"], pe)
        ax.stairs(h / h.sum(), pe, color="black", lw=2, label=r"$\gamma$ data (before weights)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$p_T$ [GeV]"); ax.set_ylabel("Unit-normalized / bin")
        ax.legend(fontsize=9); cms(ax, text=f"[{JET_LABEL[jet]}] $p_T^{{miss}}$ < {split:g}")
    save(fig, "AN2016", "Fig23_pt_spectra")

    # ---- Fig 24: photon pT weights per jet category, ee red / mumu blue
    fig, axes = grid(1, 3, ratio=False)
    for j, jet in enumerate(JETS3):
        ax = axes[0][j][0]
        for flav, col in (("ee", "#e42536"), ("mumu", "#5790fc")):
            W = WD[f"{flav}_{jet}"]
            ax.stairs(W["pt_weights"], W["pt_edges"], color=col, lw=2, label=FLAV_LABEL[flav])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$p_T^{\gamma}$ [GeV]"); ax.set_ylabel("photon weight")
        ax.legend(fontsize=10); cms(ax, text=f"[{JET_LABEL[jet]}] data weights ({SEQ})")
    save(fig, "AN2016", "Fig24_photon_weights")

    # ---- Figs 25-27: photon data, genuine vs instrumental MET (MC truth)
    def decomposition(df_sel=lambda d: np.ones(len(d), bool)):
        inst = pmc_k[instr_label]
        gen = pd.concat([df for g, df in pmc_k.items() if g != instr_label], ignore_index=True)
        mi, mg = df_sel(inst), df_sel(gen)
        return {"Instr. MET": (inst[mi], inst.loc[mi, "weight"]), "Genuine MET": (gen[mg], gen.loc[mg, "weight"])}
    cp = {**job.cfg["control_plots"]["variables"], "MET": {**job.cfg["control_plots"]["variables"]["PuppiMET_pt"],
                                                           "xlabel": f"$p_T^{{miss}}$ ({job.met_label}) [GeV]"}}
    # the control-plot yields are a valid reference only when the photon selection equals the frozen CR one
    ypath = job.out / "control_plots" / "photonCR_yields.csv"
    yields = pd.read_csv(ypath) if job.dphi_col == job.FROZEN_DPHI and job.met_col == "PuppiMET_pt" and ypath.exists() else None
    fig, axes = grid(1, 2)
    for j, var in enumerate(("photon_pt", "MET")):
        res = stack_panel(axes[0][j], cp[var], var, (pdata, pdata["weight"]), decomposition(),
                          "photon data, jet-inclusive\nMC $\\times$ per-window k", ratio_label="Data / MC")
        if var == "MET" and yields is not None:
            ref = yields[yields["category"] == "inclusive"].iloc[0]
            checks.append(("AN2016 Fig 25", "photon CR data/MC inclusive", res["data"] / res["pred"], ref["data"] / ref["mc"]))
    save(fig, "AN2016", "Fig25_photon_genuine_vs_instr")
    fig, axes = grid(1, 3)
    for j, jet in enumerate(JETS3):
        d = pdata[P.jet_category(pdata, jet)]
        stack_panel(axes[0][j], cp["MET"], "MET", (d, d["weight"]),
                    decomposition(lambda x, jet=jet: P.jet_category(x, jet)), f"[{JET_LABEL[jet]}] photon data", ratio_label="Data / MC")
    save(fig, "AN2016", "Fig26_photon_genuine_vs_instr_jets")
    fig, axes = grid(1, 3, ratio=False)
    frac_rows = []
    for j, jet in enumerate(JETS3):
        ax = axes[0][j][0]
        edges = P.edges_of(cp["MET"])
        comp = {}
        for lab, (df, w) in decomposition(lambda x, jet=jet: P.jet_category(x, jet)).items():
            dfw = df.assign(weight=np.asarray(w))
            wsum = sum(job.apply_weights(dfw, WD[f"{flav}_{jet}"]) for flav in FLAVS)
            comp[lab] = (df, np.asarray(w), wsum)
            h, _ = P.hist(df["MET"], wsum, edges)
            ax.stairs(h, edges, lw=2, color=color(lab), label=f"{lab} (after $p_T$ weights)")
        for thr in (split, 125.0):
            b = {lab: v[1][v[0]["MET"].to_numpy() > thr].sum() for lab, v in comp.items()}
            a = {lab: v[2][v[0]["MET"].to_numpy() > thr].sum() for lab, v in comp.items()}
            frac_rows.append({"jet": jet, "MET_threshold": thr,
                              "genuine_fraction_before": b["Genuine MET"] / (b["Genuine MET"] + b["Instr. MET"]),
                              "genuine_fraction_after": a["Genuine MET"] / (a["Genuine MET"] + a["Instr. MET"])})
        ax.set_yscale("log"); ax.set_xlabel(cp["MET"]["xlabel"]); ax.set_ylabel("Events / bin")
        ax.legend(fontsize=9); cms(ax, text=f"[{JET_LABEL[jet]}] MC $\\times$ k $\\times$ ($\\mu\\mu$+ee) weights")
    save(fig, "AN2016", "Fig27_genuine_vs_instr_after_weights")
    pd.DataFrame(frac_rows).to_csv(OUT / "AN2016" / "genuine_met_fraction.csv", index=False)

    # ---- Fig 28: pT, eta, Nvtx after reweighting, ee+mumu and jet categories combined
    zc = pd.concat([zs[(f, j)] for f in FLAVS for j in JETS3], ignore_index=True)
    gparts = [photon_pred(f, j) for f in FLAVS for j in JETS3]
    gc = pd.concat([g for g, _ in gparts], ignore_index=True)
    wc = np.concatenate([w for _, w in gparts])
    fig, axes = grid(1, 3)
    for j, key in enumerate(("pt", "boson_eta", "nvtx")):
        overlay_panel(axes[0][j], spec_of(key), VAR[key], (zc, zc["weight"]), (gc, wc),
                      ("Z: data $-$ non-DY MC", r"reweighted $\gamma$ data"),
                      f"ee+$\\mu\\mu$, 0/$\\geq$1/VBF combined, $p_T^{{miss}}$ < {split:g}\n{REPRO}")
    save(fig, "AN2016", "Fig28_after_reweighting")

    # ---- Figs 29/30: MET and MT, ee (top) / mumu (bottom) x jet categories, MET < split
    lv = pd.read_csv(job.out / "lowmet_validation" / SEQ / "lowmet_validation_yields.csv")
    for num, key in ((29, "met_lowmet"), (30, "mt_lowmet")):
        fig, axes = grid(2, 3)
        for i, flav in enumerate(("ee", "mumu")):
            for j, jet in enumerate(JETS3):
                data, comps = dilepton_vs_pred(flav, jet)
                res = stack_panel(axes[i][j], spec_of(key), VAR[key], data, comps, f"[{JET_LABEL[jet]}] {FLAV_LABEL[flav]}", blinded=True)
                if num == 29:
                    ref = lv[(lv["flavour"] == flav) & (lv["jet"] == jet)].iloc[0]
                    checks.append(("AN2016 Fig 29", f"data/pred {flav} {jet}", res["data"] / res["pred"], ref["data"] / ref["pred"]))
        save(fig, "AN2016", f"Fig{num}_{VAR[key]}_data_vs_pred")

    # ---- Fig 31: min dphi(jet, MET) for MET > 0/25/50 (jet-inclusive)
    fig, axes = grid(2, len(F["met_thresholds"]))
    for i, flav in enumerate(("ee", "mumu")):
        for j, thr in enumerate(F["met_thresholds"]):
            data, comps = dilepton_vs_pred(flav, "inclusive", lambda d, thr=thr: d["MET"] > thr)
            stack_panel(axes[i][j], spec_of("min_dphi"), VAR["min_dphi"], data, comps,
                        f"{FLAV_LABEL[flav]}, {thr:g} < $p_T^{{miss}}$ < {split:g}\n0-jet events sit in the last bin", blinded=True)
    save(fig, "AN2016", "Fig31_min_dphi_MET_thresholds")

    # ---- Fig 32: |dphi(Z, MET)|, MET > 0 only (the MET > 125 panel is signal region)
    fig, axes = grid(2, 1)
    for i, flav in enumerate(("ee", "mumu")):
        data, comps = dilepton_vs_pred(flav, "inclusive")
        stack_panel(axes[i][0], spec_of("dphi_z_met"), VAR["dphi_z_met"], data, comps,
                    f"{FLAV_LABEL[flav]}, jet-inclusive\n(AN MET > 125 panel omitted: blinded)", blinded=True)
    save(fig, "AN2016", "Fig32_dphi_Z_MET")

    # ---- Fig 33: min dphi(jet, MET), MET > 50, >= 1 jet / VBF
    thr = F["dphi_met_threshold"]
    fig, axes = grid(2, 2)
    for i, flav in enumerate(("ee", "mumu")):
        for j, jet in enumerate(("njet1", "vbf")):
            data, comps = dilepton_vs_pred(flav, jet, lambda d: d["MET"] > thr)
            stack_panel(axes[i][j], spec_of("min_dphi"), VAR["min_dphi"], data, comps,
                        f"[{JET_LABEL[jet]}] {FLAV_LABEL[flav]}, {thr:g} < $p_T^{{miss}}$ < {split:g}", blinded=True)
    save(fig, "AN2016", "Fig33_min_dphi_MET50")

    # ---- Fig 34: VBF variables
    fig, axes = grid(2, 3)
    for i, flav in enumerate(("ee", "mumu")):
        data, comps = dilepton_vs_pred(flav, "vbf")
        for j, key in enumerate(("jet_eta", "jj_deta", "jj_mass")):
            stack_panel(axes[i][j], spec_of(key), VAR[key], data, comps, f"[VBF] {FLAV_LABEL[flav]}", blinded=True)
    save(fig, "AN2016", "Fig34_vbf_variables")

    # ---- Fig 42: closure non-closure vs MET threshold per jet category
    scan = pd.read_csv(job.out / "closure" / SEQ / "threshold_scan.csv")
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for jet in JETS3:
        s = scan[scan["jet"] == jet]
        ax.errorbar(s["threshold"], s["rel_diff"], yerr=s["err"], fmt="o-", ms=4, label=JET_LABEL[jet])
    ax.axhline(0, color="gray", ls="--"); ax.set_ylim(-1, 1.5)
    ax.set_xlabel("$p_T^{miss}$ threshold [GeV]"); ax.set_ylabel(r"$(N_Z - N_\gamma)/N_\gamma$ (MC closure)")
    ax.legend(title=f"$\\mu\\mu$+ee, {SEQ} weights", fontsize=10); cms(ax, data=False)
    save(fig, "AN2016", "Fig42_closure_vs_MET_threshold")

# ================================================================ AN2020
if args.an in ("2020", "all"):
    # >= 2 jets in Figs 17, 23, 24, 26, AN2020 axes / ratio ranges (an_figures.an2020), same sequence
    # (SEQ) with weights derived here for >= 2 jets; Fig 18 / Table 20 equivalents from our photon CR and samples.
    A = F["an2020"]
    NJ = A["min_njets"]

    def geq2(df):
        return (df["njets_nominal"] >= NJ).fillna(False).to_numpy()

    def cat_mask(df, cat):
        return geq2(df) if cat == "geq2j" else P.jet_category(df, cat)

    steps = job.sequences[SEQ]
    # ---- >= 2-jet inputs and an2016 weights (data: Fig 24; MC: Fig 26)
    pd2 = pdata_low[geq2(pdata_low)]
    z2 = {f: zs[(f, "inclusive")][geq2(zs[(f, "inclusive")])] for f in FLAVS}
    WD2 = {f: job.derive_weights(pd2, z2[f], "data", steps) for f in FLAVS}
    gmc2 = pd.concat([job.load_photon(p, bare=True) for p in P.processes(job.pbase, job.cfg["photon_closure_mc_prefix"])], ignore_index=True)
    gmc2 = gmc2[geq2(gmc2)]
    dy2 = pd.concat([job.load_dilepton(p, False, low_met_only=False, bare=True)
                     for p in job.dilepton_groups()[job.cfg["dilepton_closure_mc_group"]]], ignore_index=True)
    zc2 = {f: job.dilepton_select(dy2, f, "inclusive", closure=True) for f in FLAVS}
    zc2 = {f: z[geq2(z)] for f, z in zc2.items()}
    WM2 = {f: job.derive_weights(gmc2[gmc2["MET"] < split], z[z["MET"] < split], "mc", steps) for f, z in zc2.items()}
    for f in FLAVS:
        for W in (WD2[f], WM2[f]):
            for fl in W["flags"]:
                job.note(f"[AN2020 >=2j {W['tag']} {f}] {fl}")

    # ---- Fig 17: MET in the single-photon CR, >= 2 jets, data vs MC x per-window k, composition pad
    fig, axes = grid(1, 1, comp=True)
    m2 = geq2(pdata)
    stack_panel(axes[0][0], {**A["met_photon"], "xlabel": f"$p_T^{{miss}}$ ({job.met_label}) [GeV]"}, "MET",
                (pdata[m2], pdata.loc[m2, "weight"]), {g: (df[geq2(df)], df.loc[geq2(df), "weight"]) for g, df in pmc_k.items()},
                f"single-photon CR, {JET_LABEL['geq2j']}\nMC $\\times$ per-window k", ratio_label="Data / MC",
                ratio_range=A["ratio_data"])
    save(fig, "AN2020", "Fig17_photonCR_MET")

    # ---- Fig 18 / Table 20 equivalents: photon CR (no ll-gamma CR), MC x L_rec(path)/L (brilcalc), per category
    lumi = (job.cfg["subtraction"].get("lumi_fb") or {}).get(str(args.year))
    frac = np.array([lumi["paths"][w[0]] / lumi["total"] for w in job.windows])
    pmc_b = {g: df.assign(weight=df["weight"].to_numpy() * frac[df["photon_trigger_window"].astype(int).to_numpy()]) for g, df in pmc.items()}
    zg_label = next(lab for lab, pre in job.cfg["photon_groups"].items() if any(x.startswith("znunug") for x in pre))
    ZG = A["zgamma"]
    zrows = []
    fig, axes = grid(2, 3, comp=True)
    for n, cat in enumerate(ZG["categories"]):
        axs = axes[n // 3][n % 3]
        md = cat_mask(pdata, cat)
        d = pdata[md]
        comps = {g: (df[cat_mask(df, cat)], df.loc[cat_mask(df, cat), "weight"]) for g, df in pmc_b.items()}
        res = stack_panel(axs, {**A["met_photon"], "xlabel": f"$p_T^{{miss}}$ ({job.met_label}) [GeV]"}, "MET", (d, d["weight"]), comps,
                          f"single-photon CR, {JET_LABEL[cat]}\nMC $\\times$ L$_{{rec}}$(path)/L (brilcalc)",
                          ratio_label="Data / MC", ratio_range=A["ratio_data"])
        for a in axs:
            a.axvspan(ZG["met_min"], A["met_photon"]["edges"][-1], color="gold", alpha=0.12, lw=0)
        hi = {g: (df["MET"].to_numpy() > ZG["met_min"]) for g, (df, _) in comps.items()}
        nz = float(np.asarray(comps[zg_label][1])[hi[zg_label]].sum())
        sz2 = float((np.asarray(comps[zg_label][1])[hi[zg_label]] ** 2).sum())
        no = sum(float(np.asarray(w)[hi[g]].sum()) for g, (_, w) in comps.items() if g != zg_label)
        so2 = sum(float((np.asarray(w)[hi[g]] ** 2).sum()) for g, (_, w) in comps.items() if g != zg_label)
        dh = d["MET"].to_numpy() > ZG["met_min"]
        nd, sd2 = float(d.loc[dh, "weight"].sum()), float((d.loc[dh, "weight"] ** 2).sum())
        fz = (nd - no) / nz
        zrows.append({"category": cat, "MET_min": ZG["met_min"], "data": nd, "Zgamma_MC": nz, "other_MC": no,
                      "Zgamma_purity": nz / (nz + no), "norm_factor": fz,
                      "stat_unc": np.sqrt(sd2 + so2 + fz ** 2 * sz2) / nz, "data_over_MC_all_MET": res["data"] / res["pred"]})
        if cat in ("inclusive", "njet0", "njet1", "vbf"):
            checks.append(("AN2020 Fig 18 equiv.", f"photon data, all MET, {cat}", res["data"], float(d["weight"].sum())))
            checks.append(("AN2020 Fig 18 equiv.", f"photon MC (brilcalc), all MET, {cat}", res["pred"],
                           sum(float(np.asarray(w).sum()) for _, w in comps.values())))
    axes[1][2][0].set_visible(False); axes[1][2][1].set_visible(False); axes[1][2][2].set_visible(False)
    save(fig, "AN2020", "Fig18equiv_photonCR_MET_Zgamma")
    ztab = pd.DataFrame(zrows)
    ztab.to_csv(OUT / "AN2020" / "table20equiv_zgamma_norm.csv", index=False)
    job.note("Table 20 equivalent (Zgamma normalization, photon CR):\n" + ztab.to_string(index=False))

    # ---- Fig 23: Nvtx, |eta|, pT of the low-MET dilepton (left) and photon (right) samples, >= 2 jets
    dyl = pd.concat([job.load_dilepton(p, False, low_met_only=True) for p in job.dilepton_groups()["DY"]], ignore_index=True)
    dy_inc = pd.concat([job.dilepton_select(dyl, f, "inclusive") for f in FLAVS], ignore_index=True)
    dy_inc = dy_inc[geq2(dy_inc)]
    zinc = pd.concat([z2[f] for f in FLAVS], ignore_index=True)
    zdata = zinc[zinc["group"] == "DATA"]
    zcomps = {"DY": (dy_inc, dy_inc["weight"])}
    zcomps.update({g: (zinc[zinc["group"] == g], -zinc.loc[zinc["group"] == g, "weight"]) for g in NONDY})
    pcomps = {g: (df[(df["MET"] < split) & geq2(df)], df.loc[(df["MET"] < split) & geq2(df), "weight"]) for g, df in pmc_k.items()}
    fig, axes = grid(3, 2, comp=True)
    for i, (zkey, gkey, var) in enumerate((("nvtx", "nvtx", "PV_npvsGood"), ("abseta_ll", "abseta_photon", "abseta"), ("pt", "pt", "boson_pt"))):
        stack_panel(axes[i][0], A[zkey], var, (zdata, zdata["weight"]), zcomps,
                    f"dilepton, {JET_LABEL['geq2j']}, $p_T^{{miss}}$ < {split:g}", ratio_label="Data / MC", ratio_range=A["ratio_data"])
        stack_panel(axes[i][1], A[gkey], var, (pd2, pd2["weight"]), pcomps,
                    f"photon, {JET_LABEL['geq2j']}, $p_T^{{miss}}$ < {split:g}\nMC $\\times$ k", ratio_label="Data / MC",
                    ratio_range=A["ratio_data"])
    save(fig, "AN2020", "Fig23_lowMET_dilepton_vs_photon")

    # ---- Fig 24: >= 2-jet data weights vs Nvtx, |eta| (flat: an2016 sequence), pT
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.5))
    fcol = {"mumu": "#5790fc", "ee": "#e42536"}
    for flav in FLAVS:
        W = WD2[flav]
        c = np.asarray(W["nvtx_points"]["centers"])
        axs[0, 0].errorbar(c, W["nvtx_points"]["ratio"], yerr=W["nvtx_points"]["err"], fmt="+", color=fcol[flav], alpha=0.7)
        a_, b_ = W["nvtx_pol1"]["a"], W["nvtx_pol1"]["b"]
        axs[0, 0].plot(c, a_ + b_ * c, color=fcol[flav], label=FLAV_LABEL[flav])
        axs[0, 1].stairs(W["abseta_weights"], W["abseta_edges"], color=fcol[flav], lw=1.5, label=FLAV_LABEL[flav])
        # AN2020 convention: photon data prescale-corrected, so the pT weight = ours x L_rec(path)/L of the bin's window
        pe_, pw_ = np.asarray(W["pt_edges"]), np.asarray(W["pt_weights"])
        pc_ = 0.5 * (pe_[1:] + pe_[:-1])
        pfr = np.array([next((fr for w_, fr in zip(job.windows, frac) if w_[1] <= c_ < (w_[2] if w_[2] is not None else np.inf)), 1.0)
                        for c_ in pc_])
        axs[1, 0].errorbar(pc_, pw_ * pfr, xerr=0.5 * np.diff(pe_), yerr=np.asarray(W["pt_weight_errors"]) * pfr, fmt="none",
                           color=fcol[flav], label=FLAV_LABEL[flav])
    X = A["weights_xlim"]
    axs[0, 0].set_xlim(*X["nvtx"]); axs[0, 0].set_ylim(0, 2); axs[0, 0].set_xlabel("$N_{vtx}$"); axs[0, 0].set_ylabel("weight")
    axs[0, 1].set_xlim(*X["abseta"]); axs[0, 1].set_ylim(0, 2); axs[0, 1].set_xlabel(r"$|\eta|$"); axs[0, 1].set_ylabel("weight")
    axs[0, 1].text(0.5, 0.75, f"not reweighted\n({SEQ} sequence: Nvtx $\\to$ $p_T$)", transform=axs[0, 1].transAxes, ha="center", fontsize=12)
    axs[1, 0].set_xlim(*X["pt"]); axs[1, 0].set_ylim(0, None); axs[1, 0].set_xlabel("$p_T$ [GeV]")
    axs[1, 0].set_ylabel(r"weight $\times$ L$_{rec}$(path)/L")
    for a in (axs[0, 0], axs[0, 1], axs[1, 0]):
        a.legend(fontsize=10, title=f"{JET_LABEL['geq2j']}, data weights", title_fontsize=10); cms(a)
    axs[1, 1].axis("off")
    axs[1, 1].text(0.0, 0.9, f"data weights, {SEQ}, {JET_LABEL['geq2j']}\n(AN2020: one curve per year, 'll')\n"
                   "pT weights x L$_{rec}$(path)/L (brilcalc): AN2020 convention\n(prescale-corrected photon data); "
                   "the weights applied\nin our method absorb the prescale",
                   va="top", fontsize=12)
    save(fig, "AN2020", "Fig24_weights")

    # ---- Fig 26: MET closure, mumu+ee, >= 2 jets, composition pad (DY = 100 %)
    gs, zz = [], []
    for flav in FLAVS:
        g = gmc2.copy(); g["w"] = job.apply_weights(g, WM2[flav]); gs.append(g)
        zz.append(zc2[flav].assign(w=zc2[flav]["weight"]))
    z, g = pd.concat(zz, ignore_index=True), pd.concat(gs, ignore_index=True)
    fig, axes = grid(1, 1, comp=True)
    spec = A["closure_met"]
    overlay_panel([axes[0][0][0], axes[0][0][2]], spec, "MET", (z, z["w"]), (g, g["w"]),
                  ("DY MC", r"reweighted $\gamma$+jets MC"), f"$\\mu\\mu$+ee, {JET_LABEL['geq2j']}\n{REPRO}; last bin = overflow",
                  ref_color="#92dadd", data=False, ratio_label=r"$\gamma$+jets / DY", ratio_range=A["ratio_closure"])
    edges = P.edges_of(spec)
    hep.histplot(np.ones(len(edges) - 1), bins=edges, histtype="fill", color="#92dadd", ax=axes[0][0][1])
    axes[0][0][1].set_ylim(0, 1.05); axes[0][0][1].set_ylabel("DY fraction", fontsize=10)
    save(fig, "AN2020", "Fig26_closure_MET")
    gz2 = g.loc[g["MET"] >= split, "w"].sum() / z.loc[z["MET"] >= split, "w"].sum()
    job.note(f"AN2020 Fig 26 (>= 2 jets): closure gamma/Z at MET > {split:g} = {gz2:.4f}")
    # the >= 2-jet MC weights reproduce the >= 2-jet DY MC total below the split by construction (pT step absolute)
    checks.append(("AN2020 Fig 26", f"weighted gamma / DY MC at MET < {split:g}, >= 2 jets",
                   g.loc[g["MET"] < split, "w"].sum() / z.loc[z["MET"] < split, "w"].sum(), 1.0))

# ================================================================ index + verification
INFO = {
    "AN2016/Fig19_closure_MET": ("AN2016 Fig. 19, printed p. 29 (PDF p. 31)", "MC closure, MET, 0 jets / >=1 jet / VBF"),
    "AN2016/Fig20_closure_MT": ("AN2016 Fig. 20, p. 30 (PDF 32)", "MC closure, MT"),
    "AN2016/Fig21_closure_balance": ("AN2016 Fig. 21, p. 30 (PDF 32)", "MC closure, MET/pT balance"),
    "AN2016/Fig22_closure_min_delta_phi_jet_MET": ("AN2016 Fig. 22, p. 30 (PDF 32)", "MC closure, min dphi(jet, MET)"),
    "AN2016/Fig23_pt_spectra": ("AN2016 Fig. 23, p. 31 (PDF 33)", "ee, mumu, gamma pT spectra per jet category"),
    "AN2016/Fig24_photon_weights": ("AN2016 Fig. 24, p. 31 (PDF 33)", "photon pT weights, ee red / mumu blue"),
    "AN2016/Fig25_photon_genuine_vs_instr": ("AN2016 Fig. 25, p. 32 (PDF 34)", "photon data, genuine vs instrumental MET: pT, MET"),
    "AN2016/Fig26_photon_genuine_vs_instr_jets": ("AN2016 Fig. 26, p. 32 (PDF 34)", "same, MET per jet category"),
    "AN2016/Fig27_genuine_vs_instr_after_weights": ("AN2016 Fig. 27, p. 32 (PDF 34)", "genuine vs instrumental MET after the pT weights"),
    "AN2016/Fig28_after_reweighting": ("AN2016 Fig. 28, p. 33 (PDF 35)", "pT, eta, Nvtx after reweighting, combined"),
    "AN2016/Fig29_MET_data_vs_pred": ("AN2016 Fig. 29, p. 34 (PDF 36)", "MET data vs prediction, ee/mumu x jet category"),
    "AN2016/Fig30_MT_data_vs_pred": ("AN2016 Fig. 30, p. 34 (PDF 36)", "MT data vs prediction"),
    "AN2016/Fig31_min_dphi_MET_thresholds": ("AN2016 Fig. 31, p. 35 (PDF 37)", "min dphi(jet, MET), MET > 0/25/50"),
    "AN2016/Fig32_dphi_Z_MET": ("AN2016 Fig. 32, p. 36 (PDF 38)", "|dphi(Z, MET)|"),
    "AN2016/Fig33_min_dphi_MET50": ("AN2016 Fig. 33, p. 37 (PDF 39)", "min dphi(jet, MET), MET > 50, >=1 jet / VBF"),
    "AN2016/Fig34_vbf_variables": ("AN2016 Fig. 34, p. 37 (PDF 39)", "VBF jet eta, deta_jj, m_jj"),
    "AN2016/Fig42_closure_vs_MET_threshold": ("AN2016 Fig. 42, p. 50 (PDF 52)", "reweighting systematic vs MET threshold"),
    "AN2020/Fig17_photonCR_MET": ("AN2020 Fig. 17, p. 34 (PDF 36)", "MET in the single-photon CR, data vs MC x k, >= 2 jets"),
    "AN2020/Fig18equiv_photonCR_MET_Zgamma": ("AN2020 Fig. 18 + Table 20, p. 35 (PDF 37): equivalent",
                                              "photon-CR MET per category, MC x brilcalc L_rec/L, Zgamma region shaded; "
                                              "Zgamma normalization in AN2020/table20equiv_zgamma_norm.csv"),
    "AN2020/Fig23_lowMET_dilepton_vs_photon": ("AN2020 Fig. 23, p. 41 (PDF 43)", "Nvtx, |eta|, pT: low-MET dilepton vs photon, >= 2 jets"),
    "AN2020/Fig24_weights": ("AN2020 Fig. 24, p. 42 (PDF 44)", "weights vs Nvtx, |eta|, pT, >= 2 jets"),
    "AN2020/Fig26_closure_MET": ("AN2020 Fig. 26, p. 43 (PDF 45)", "MET closure, >= 2 jets"),
}
DIFFS = ("Common differences from the ANs: UL NanoAODv15; MET split {s:g} (AN2016 none, AN2020 120); barrel photons "
         "(AN2020 |eta| < 2.5, pT > 60); AN2016 figures in our jet categories, AN2020 figures >= 2 jets (njets_nominal, pT > 30) with "
         "{seq} weights derived for >= 2 jets; AN2020 bin edges read off the AN figures; {seq} weights in every figure; e->gamma veto; "
         "no genuine-MET subtraction; dilepton data only at MET < {s:g} (blinded above), so the AN MET > 125 panel of Fig. 32 "
         "is omitted; data/MC ratio pads {r} (AN2016) and as in AN2020 for the AN2020 figures. AN2020 Fig. 18 / Table 20 have no "
         "direct equivalent (ll-gamma CR, Zgamma->ll MC, FSR overlap removal): replaced by the photon CR at MET > {zm}, "
         "Zgamma->nunugamma normalization per category, MC x brilcalc L_rec/L, reported only (not applied in step 4)."
         ).format(s=split, seq=SEQ, r=RATIO_DATA, zm=F["an2020"]["zgamma"]["met_min"])
lines = [f"# AN data-estimation figure reproductions ({args.year}, {job.variation}, MET = {job.met_col}, "
         f"min dphi column {job.dphi_col})", "", DIFFS, "",
         "| file | AN figure | content |", "|---|---|---|"]
for f in made:
    ref, what = INFO.get(f, ("", ""))
    lines.append(f"| [{f}.pdf]({f}.pdf) | {ref} | {what} |")
(OUT / "index.md").write_text("\n".join(lines) + "\n")

ver = ["# Verification", "", "| figure | quantity | figure value | photon_dy output | match |", "|---|---|---|---|---|"]
bad = 0
for fig_, q, mine, ref in checks:
    ok = abs(mine - ref) <= 1e-6 * max(1.0, abs(ref))
    bad += not ok
    ver.append(f"| {fig_} | {q} | {mine:.6g} | {ref:.6g} | {'OK' if ok else 'MISMATCH'} |")
ver += ["", "Dilepton data maximum MET < split asserted at load time: OK."]
if (OUT / "AN2016" / "genuine_met_fraction.csv").exists():
    ver += ["", "Genuine-MET fraction of the photon sample (MC x k), before / after the pT weights (AN2016: 40 % / 25 % at MET > 125):",
            "", "```", pd.read_csv(OUT / "AN2016" / "genuine_met_fraction.csv").to_string(index=False, float_format=lambda x: f"{x:.3f}"), "```"]
if (OUT / "AN2020" / "table20equiv_zgamma_norm.csv").exists():
    ver += ["", "AN2020 Table 20 equivalent: Zgamma->nunugamma normalization from the photon CR (MC x brilcalc L_rec/L), reported only "
            "(AN2020 Table 20, 2018: 0.999 +- 0.043 from the ll-gamma CR, >= 2 jets):",
            "", "```", pd.read_csv(OUT / "AN2020" / "table20equiv_zgamma_norm.csv").to_string(index=False, float_format=lambda x: f"{x:.4g}"), "```"]
(OUT / "verification.md").write_text("\n".join(ver) + "\n")
job.note("\n".join(ver))
if bad:
    raise SystemExit(f"{bad} verification mismatches")
