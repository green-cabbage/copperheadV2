#!/usr/bin/env python3
"""Which variables drive the high-MET MC closure mismatch (weighted gamma+jets MC vs DY MC).

Frames, selections and weights exactly as PhotonDY.run_closure / _closure_one (photon_dy.py): gamma+jets MC with
the bare weight x the stored MC weights of the scan sequence, DY MC closure-selected (low-MET CR cuts without
the MET cut). Settings: configs/xzz2l2nu_photon_dy.yaml highmet_scan. Per closure panel (jet category x mumu / ee / mumu+ee)
and variable X:
  M1  tail closure vs X: R_t(X) = f_gamma(MET > t | X bin) / f_Z(MET > t | X bin), chi2 of R against the overall
      ratio (side-only variables: that side's f per bin against the other side's overall fraction)
  M2  X shape gamma vs Z for all MET and for MET > ranking threshold (chi2/ndof), and the split of the tail-fraction
      difference F_gamma - F_Z = sum (p_gamma - p_Z) f_Z ("population") + sum p_gamma (f_gamma - f_Z) ("response")
  M3  trial extra 1D gamma -> Z shape weight in X (trial_region), applied after the sequence and rescaled to keep the
      gamma total; closure ratios / pulls above the thresholds, MET chi2/ndof and boson-pT chi2/ndof before -> after
  M4  (cut_scan categories) trial cuts X < c / X >= c at the quantile edges and X exists / missing, applied to both
      sides, MC weights re-derived as run_weights (MET < met_split), closure redone; kept Z / gamma fractions, the MET
      chi2/ndof below and above met_split reported (option A = cut, option B = SF = M3; judged above met_split)
Ranking per panel by the M3 / M4 gain in |1 - r(MET > ranking threshold)|. Correlation maps: weighted Pearson (pairwise
complete rows), inclusive category, Z mumu+ee and gamma+jets (weight = sum of its mumu and ee prediction weights,
as the mumu+ee closure panel), after MET > each correlation cut; gamma - Z difference maps on the shared variables.
Needs the photon_dy weights and closure of the same variation (reproduced first; the run stops if they differ).
Output: <photon_dy_weights_closure/<variation>>/highmet_scan/.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.highmet_closure_scan [--year 2018] [--variation pf]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.copperhead.xzz_photon_dy import photon_dy as P

ap = argparse.ArgumentParser()
ap.add_argument("--year", default="2018")
ap.add_argument("--variation", default=None)
ap.add_argument("--test", action="store_true", help="quick test: first photon / DY process only, inclusive panels")
ap.add_argument("--skip-m123", action="store_true", help="keep the M1-M3 ranking files of an earlier run; run M4 + maps")
ap.add_argument("--lowmet-sf-check", action="store_true",
                help="M1-M3 only, with highmet_scan.lowmet_sf_check (trial region, variables); output <out>/lowmet_sf_check")
ap.add_argument("--out", default=None, help="output directory (default <photon_dy_weights_closure/<variation>>/highmet_scan)")
args = ap.parse_args()

job = P.PhotonDY(args.year, variation=args.variation)
H = job.cfg["highmet_scan"]
SEQ, THR, RT = H["sequence"], [float(t) for t in H["thresholds"]], float(H["ranking_threshold"])
DERIVED = ["dphi_boson_jet1", "abs_dilepton_eta"] + [f"abs_jet{i}_eta_nominal" for i in range(1, 5)]
SHARED = [v for g in H["groups"].values() for v in g]
GROUP = {v: g for g, vs in H["groups"].items() for v in vs}
STORED = [v for v in SHARED if v not in DERIVED]
ZONLY, GONLY = H["z_only"], H["gamma_only"]
ID = ["run", "luminosityBlock", "event"]
OUT = Path(args.out) if args.out else job.out / "highmet_scan"
if args.lowmet_sf_check:
    LC = H["lowmet_sf_check"]
    H = {**H, "trial_region": LC["trial_region"]}
    SHARED = [v for v in SHARED if v in LC["variables"]]
    STORED = [v for v in SHARED if v not in DERIVED]
    OUT = OUT / "lowmet_sf_check"
(OUT / "variables").mkdir(parents=True, exist_ok=True)
log = []


def note(m):
    print(m, flush=True)
    log.append(m)


def add_optional(base, names):
    have = {c.lstrip("?") for c in list(base) + job.extra_cols}
    return list(base) + [f"?{n}" for n in dict.fromkeys(names) if n not in have]


extra = STORED + ["jet1_phi_nominal", "dilepton_phi"] + ID
job.PHOTON_COLS = add_optional(P.PhotonDY.PHOTON_COLS, extra + GONLY + ["photon_eta"])
job.DILEPTON_COLS = add_optional(P.PhotonDY.DILEPTON_COLS, extra + ZONLY)


def dphi(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return np.where(d > np.pi, 2 * np.pi - d, d)


def finish(df):
    df["dphi_boson_jet1"] = dphi(df["dilepton_phi"], df["jet1_phi_nominal"])
    for c in ["dilepton_eta"] + [f"jet{i}_eta_nominal" for i in range(1, 5)]:   # symmetric versions of the signed eta
        if c in df:                                                              # variables (loaded ones; --lowmet-sf-check has fewer)
            df[f"abs_{c}"] = df[c].abs()
    keep64 = {"weight", "MET", "boson_pt", "abseta", "PV_npvsGood", "wgt_nominal", *job.cfg["closure"]["bare_weight_columns"]}
    for c in df.columns:
        if df[c].dtype == np.float64 and c not in keep64:
            df[c] = df[c].astype(np.float32)
    return df


# ---------------------------------------------------------------- frames as run_closure
W = job.load_weights(SEQ, "mc")
pprocs = P.processes(job.pbase, job.cfg["photon_closure_mc_prefix"])
zprocs = job.dilepton_groups()[job.cfg["dilepton_closure_mc_group"]]
if args.test:
    pprocs, zprocs = pprocs[:1], zprocs[:1]
FLAVS, JETS = job.cfg["selection"]["flavours"], job.cfg["selection"]["jet_categories"]
if args.test:
    JETS = ["inclusive"]
gmc = finish(pd.concat([job.load_photon(p, bare=True) for p in pprocs], ignore_index=True))
parts = []
for p in zprocs:
    d = job.load_dilepton(p, False, low_met_only=False, bare=True)
    d = pd.concat([job.dilepton_select(d, f, "inclusive", closure=True) for f in FLAVS])   # superset of every panel
    parts.append(finish(d.reset_index(drop=True)))
    del d
dy = pd.concat(parts, ignore_index=True)
del parts
note(f"gamma+jets MC {len(gmc)} rows ({len(pprocs)} processes); DY MC closure-selected {len(dy)} rows ({len(zprocs)} processes)")
note(f"photon side: max |photon_eta - dilepton_eta| = {np.nanmax(np.abs(gmc['photon_eta'] - gmc['dilepton_eta'])):.3g}")
present = {v: (v in gmc.columns, v in dy.columns) for v in SHARED + ZONLY + GONLY}
missing = [v for v, (a, b) in present.items() if (v in SHARED and not (a and b)) or (v in ZONLY and not b) or (v in GONLY and not a)]
if missing:
    note(f"WARNING: variables not found, skipped: {missing}")
SHARED = [v for v in SHARED if v not in missing]
ZONLY = [v for v in ZONLY if v not in missing]
GONLY = [v for v in GONLY if v not in missing]

# panels: (gamma row indices, gamma weights, Z row indices, Z weights)
panels = {}
for jet in JETS:
    gidx = np.flatnonzero(P.jet_category(gmc, jet))
    gsub = gmc.iloc[gidx]
    per = {}
    for f in FLAVS:
        per[f] = (gidx, job.apply_weights(gsub, W[f"{f}_{jet}"]),
                  (zi := job.dilepton_select(dy, f, jet, closure=True).index.to_numpy()), dy["weight"].to_numpy()[zi])
        panels[(jet, f)] = per[f]
    panels[(jet, "+".join(FLAVS))] = tuple(np.concatenate([per[f][k] for f in FLAVS]) for k in range(4))
    del gsub
GMET, ZMET = gmc["MET"].to_numpy(float), dy["MET"].to_numpy(float)


def tail(met, w, t):
    m = met > t
    return w[m].sum(), np.sqrt((w[m] ** 2).sum())


def closure_numbers(jet, gi, gw, zi, zw):
    """r = N_gamma / N_Z and the threshold-scan pull (N_Z - N_gamma) / N_gamma / err above each threshold, MET chi2
    (MET binning of the closure: per category where closure.variables_by_jet sets one)."""
    out = {}
    for t in THR:
        ng, sg = tail(GMET[gi], gw, t)
        nz, sz = tail(ZMET[zi], zw, t)
        rel = (nz - ng) / ng if ng else np.nan
        err = np.sqrt(sz ** 2 / ng ** 2 + (nz * sg / ng ** 2) ** 2) if ng else np.nan
        out[f"r{t:g}"], out[f"pull{t:g}"] = (ng / nz if nz else np.nan), rel / err
    e = P.edges_of(job.closure_vars_by_jet.get(jet, {}).get("MET", job.cfg["closure"]["variables"]["MET"]))
    hz, ez = P.hist(ZMET[zi], zw, e)
    hg, eg = P.hist(GMET[gi], gw, e)
    c2, nd = P.chi2_ndof(hz, ez, hg, eg)
    out["met_chi2ndof"] = c2 / nd if nd else np.nan
    k = int(np.searchsorted(e, job.split))
    for tag, sl in (("low", slice(0, k)), ("high", slice(k, None))):
        c2, nd = P.chi2_ndof(hz[sl], ez[sl], hg[sl], eg[sl])
        out[f"met_chi2ndof_{tag}"] = c2 / nd if nd else np.nan
    pe = np.asarray(job.cfg["reweighting"]["pt_edges"])
    hz, ez = P.hist(dy["boson_pt"].to_numpy()[zi], zw, pe)
    hg, eg = P.hist(gmc["boson_pt"].to_numpy()[gi], gw, pe)
    c2, nd = P.chi2_ndof(hz, ez, hg, eg)
    out["pt_chi2ndof"] = c2 / nd if nd else np.nan
    return out


# ---------------------------------------------------------------- reproduction of the closure outputs
cdir = job.out / "closure" / SEQ
cs, ts = pd.read_csv(cdir / "closure_summary.csv"), pd.read_csv(cdir / "threshold_scan.csv")
before, bad = {}, 0
for (jet, f), (gi, gw, zi, zw) in panels.items():
    before[(jet, f)] = b = closure_numbers(jet, gi, gw, zi, zw)
    row = cs[(cs["jet"] == jet) & (cs["flavour"] == f) & (cs["variable"] == "MET")].iloc[0]
    # rtol 1e-4: the scan frames are float32 (the closure's float64), which moves sums at the 1e-6 level
    dev = [abs(b["met_chi2ndof"] / (row["chi2"] / row["ndof"]) - 1)]
    if "+" in f:
        for t in THR:
            s = ts[(ts["jet"] == jet) & (ts["threshold"] == t)]
            if len(s):
                dev.append(abs(b[f"pull{t:g}"] / (s["rel_diff"] / s["err"]).iloc[0] - 1))
    ok = bool(np.nanmax(dev) < 1e-4)
    bad += not ok
    note(f"{'OK ' if ok else 'BAD'} reproduction {jet} {f} (max rel dev {np.nanmax(dev):.1e}): MET chi2/ndof {b['met_chi2ndof']:.4g} (closure {row['chi2'] / row['ndof']:.4g}), "
         + ", ".join(f"r{t:g} {b[f'r{t:g}']:.4f} pull {b[f'pull{t:g}']:.2f}" for t in THR))
if bad and not args.test:
    raise SystemExit(f"{bad} panels do not reproduce the closure outputs; stopping")


# ---------------------------------------------------------------- consistency (highmet_scan.consistency)
CONS = H.get("consistency")


def consistency(df, key, name, title):
    """Per candidate (key columns + jet) and flavour: worst |pull| over the consistency thresholds after the change,
    no threshold worse than before (tolerance), pass; then mumu and ee side by side. Writes <name>.csv / .md."""
    if CONS is None or df is None or not len(df):
        return
    T, F = [float(t) for t in CONS["thresholds"]], CONS["flavours"]
    excl = set(CONS.get("exclude", []))
    d = df[df["flavour"].isin(F) & ~df["variable"].str.split(" & ").map(lambda vs: bool(excl & set(vs)))].copy()
    after = np.column_stack([d[f"pull{t:g}_after"].abs() for t in T])
    beforep = np.column_stack([d[f"pull{t:g}_before"].abs() for t in T])
    d["worst_abs_pull"] = np.where(np.isnan(after).any(axis=1), np.inf, np.nanmax(np.where(np.isnan(after), -1, after), axis=1))
    d["no_threshold_worse"] = (after <= beforep + CONS["worse_tolerance"]).all(axis=1)
    d["pass_within"] = d["worst_abs_pull"] <= CONS["max_abs_pull"]
    d["pass"] = d["pass_within"] & d["no_threshold_worse"]
    keep = [f"r{t:g}_after" for t in T] + [f"pull{t:g}_after" for t in T] + ["worst_abs_pull", "no_threshold_worse", "pass"] + \
           [c for c in ("keep_Z", "keep_gamma", "pt_chi2ndof_after") if c in d]
    idx = ["jet", *key, "group"]
    w = d.set_index(idx + ["flavour"])[keep].unstack("flavour")   # keeps all-NaN columns (pivot_table drops them)
    w.columns = [f"{f}:{c}" for c, f in w.columns]
    for f in F:   # a flavour without rows (should not happen) still gets its columns
        for c in keep:
            if f"{f}:{c}" not in w:
                w[f"{f}:{c}"] = np.nan
    w = w.reset_index()
    w["passes"] = sum(w[f"{f}:pass"].astype(bool) for f in F)
    w["worse_flavour_worst_pull"] = w[[f"{f}:worst_abs_pull" for f in F]].max(axis=1)
    w["met_proxy"] = w["group"].eq("met")
    w = w.sort_values(["passes", "worse_flavour_worst_pull"], ascending=[False, True])
    w.to_csv(OUT / f"{name}.csv", index=False)
    b0 = d.drop_duplicates(["jet", "flavour"]).set_index(["jet", "flavour"])
    md = [f"# {title}", "",
          f"Pass: |pull| <= {CONS['max_abs_pull']} above MET {', '.join(f'{t:g}' for t in T)} in each of {', '.join(F)}, and no "
          f"threshold worse than before (|pull after| <= |pull before| + {CONS['worse_tolerance']}). pull = (N_Z - N_gamma) / N_gamma / err. "
          f"met_proxy = MET-type variable. Excluded from this ranking: {', '.join(sorted(excl)) or 'none'}.", "", "Before:", ""]
    md += [pd.DataFrame([{"jet": j, "flavour": f, **{f"r{t:g}": b0.loc[(j, f), f"r{t:g}_before"] for t in T},
                          **{f"pull{t:g}": b0.loc[(j, f), f"pull{t:g}_before"] for t in T}} for j, f in b0.index]).to_markdown(index=False, floatfmt=".3f"), ""]
    show = ["jet", *key, "group", "met_proxy", "passes"] + [f"{f}:{c}" for f in F for c in
            [f"r{t:g}_after" for t in T] + [f"pull{t:g}_after" for t in T] + ["pass"]] + \
           [f"{F[0]}:{c}" for c in ("keep_Z", "keep_gamma") if f"{F[0]}:{c}" in w] + [f"{f}:pt_chi2ndof_after" for f in F if f"{f}:pt_chi2ndof_after" in w]
    for jet, x in w.groupby("jet", sort=False):
        md += [f"## {jet}: passing in both flavours ({int((x['passes'] == len(F)).sum())})", "",
               x[x["passes"] == len(F)][show].to_markdown(index=False, floatfmt=".3f"), "",
               f"## {jet}: passing in one flavour only ({int((x['passes'] == 1).sum())}, top 15)", "",
               x[x["passes"] == 1][show].head(15).to_markdown(index=False, floatfmt=".3f"), "",
               f"## {jet}: closest misses (top 15 by the worse flavour's worst |pull|)", "",
               x[x["passes"] == 0][show].head(15).to_markdown(index=False, floatfmt=".3f"), ""]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    note(f"{name}: {int((w['passes'] == len(F)).sum())} candidates pass in both flavours, {int((w['passes'] == 1).sum())} in one")


# ---------------------------------------------------------------- binning and metrics
def wquantile_edges(x, w, n):
    m = np.isfinite(x)
    x, w = x[m], w[m]
    if not len(x):
        return None
    u = np.unique(x)
    if len(u) <= H["max_integer_bins"] and np.allclose(u, np.round(u)):
        return np.concatenate([u - 0.5, [u[-1] + 0.5]])
    o = np.argsort(x)
    cw = np.cumsum(np.abs(w[o]))
    q = np.interp(np.linspace(0, 1, n + 1)[1:-1] * cw[-1], cw, x[o])
    e = np.unique(np.concatenate([[x.min()], q, [x.max()]]))
    e[-1] = np.nextafter(e[-1], np.inf)
    return e if len(e) > 2 else np.array([x.min(), np.nextafter(x.max(), np.inf)])


def bin_index(x, e):
    """bin 0..len(e)-2; NaN / out of range -> the extra last bin len(e)-1 ('missing')."""
    i = np.digitize(x, e) - 1
    bad_ = ~np.isfinite(x) | (i < 0) | (i > len(e) - 2)
    i[bad_] = len(e) - 1
    return i


def frac_per_bin(idx, nb, met, w, t):
    tot = np.bincount(idx, weights=w, minlength=nb)
    m = met > t
    pas = np.bincount(idx[m], weights=w[m], minlength=nb)
    w2p = np.bincount(idx[m], weights=w[m] ** 2, minlength=nb)
    w2f = np.bincount(idx[~m], weights=w[~m] ** 2, minlength=nb)
    f = np.divide(pas, tot, out=np.full(nb, np.nan), where=tot != 0)
    err = np.sqrt(np.divide((1 - f) ** 2 * w2p + f ** 2 * w2f, tot ** 2, out=np.full(nb, np.nan), where=tot != 0))
    return f, err, tot


def chi2_flat(r, e, r0):
    ok = np.isfinite(r) & np.isfinite(e) & (e > 0)
    return (float(np.sum((r[ok] - r0) ** 2 / e[ok] ** 2)), int(ok.sum()))


def shape_chi2(gi_, gw, zi_, zw, nb):
    hg, hz = np.bincount(gi_, weights=gw, minlength=nb), np.bincount(zi_, weights=zw, minlength=nb)
    eg, ez = np.bincount(gi_, weights=gw ** 2, minlength=nb), np.bincount(zi_, weights=zw ** 2, minlength=nb)
    if hg.sum() <= 0 or hz.sum() <= 0:
        return np.nan, hg, hz
    c2, nd = P.chi2_ndof(hz / hz.sum(), ez / hz.sum() ** 2, hg / hg.sum(), eg / hg.sum() ** 2)
    return (c2 / nd if nd else np.nan), hg, hz


plt, hep = P.cms_style()
if args.skip_m123:   # M1-M3 outputs of an earlier run of the same inputs are kept
    note(f"M1-M3 skipped (--skip-m123); kept {OUT / 'ranking_all.csv'}")
else:
    rank_rows, side_rows = [], []
    for var in SHARED:
        gx_all, zx_all = gmc[var].to_numpy(float), dy[var].to_numpy(float)
        for (jet, f), (gi, gw, zi, zw) in panels.items():
            gx, zx, gm, zm = gx_all[gi], zx_all[zi], GMET[gi], ZMET[zi]
            e = wquantile_edges(np.concatenate([gx, zx]), np.concatenate([gw, zw]), H["n_quantile_bins"])
            if e is None:
                continue
            nb = len(e)
            ig, iz = bin_index(gx, e), bin_index(zx, e)
            b = before[(jet, f)]
            row = {"jet": jet, "flavour": f, "variable": var, "group": GROUP[var], "nbins": nb - 1,
                   "missing_frac_gamma": float(gw[ig == nb - 1].sum() / gw.sum()), "missing_frac_Z": float(zw[iz == nb - 1].sum() / zw.sum())}
            Rs = {}
            for t in THR:
                fg, egf, _ = frac_per_bin(ig, nb, gm, gw, t)
                fz, ezf, _ = frac_per_bin(iz, nb, zm, zw, t)
                R = np.divide(fg, fz, out=np.full(nb, np.nan), where=fz > 0)
                Re = np.abs(R) * np.sqrt(np.divide(egf, fg, out=np.full(nb, np.nan), where=fg > 0) ** 2
                                         + np.divide(ezf, fz, out=np.full(nb, np.nan), where=fz > 0) ** 2)
                c2, nd = chi2_flat(R, Re, b[f"r{t:g}"])
                row[f"M1_chi2ndof_t{t:g}"] = c2 / nd if nd else np.nan
                Rs[t] = (R, Re)
            # M2: shapes and population / response split at the ranking threshold
            row["M2_shape_chi2ndof_all"], hg, hz = shape_chi2(ig, gw, iz, zw, nb)
            mg, mz = gm > RT, zm > RT
            row[f"M2_shape_chi2ndof_met{RT:g}"], hgt, hzt = shape_chi2(ig[mg], gw[mg], iz[mz], zw[mz], nb)
            pg, pz = hg / hg.sum(), hz / hz.sum()
            fg, _, _ = frac_per_bin(ig, nb, gm, gw, RT)
            fz, _, _ = frac_per_bin(iz, nb, zm, zw, RT)
            Fz = float(np.nansum(pz * fz))
            row["M2_population_rel"] = float(np.nansum((pg - pz) * fz)) / Fz if Fz else np.nan
            row["M2_response_rel"] = float(np.nansum(pg * np.nan_to_num(fg - fz))) / Fz if Fz else np.nan
            # M3: trial extra shape weight in X
            sel_g = np.ones(len(gi), bool) if H["trial_region"] == "all" else gm < job.split
            sel_z = np.ones(len(zi), bool) if H["trial_region"] == "all" else zm < job.split
            tg = np.bincount(ig[sel_g], weights=gw[sel_g], minlength=nb)
            tz = np.bincount(iz[sel_z], weights=zw[sel_z], minlength=nb)
            # bins without Z (or gamma) weight get 1: e.g. a variable defined on one side only in some category
            wx = np.divide(tz / tz.sum(), tg / tg.sum(), out=np.ones(nb), where=(tg > 0) & (tz > 0))
            row["M3_gamma_frac_in_bins_without_Z"] = float(gw[(tz <= 0)[ig]].sum() / gw.sum())
            gw2 = gw * wx[ig]
            gw2 *= gw.sum() / gw2.sum()
            a = closure_numbers(jet, gi, gw2, zi, zw)
            for t in THR:
                row[f"r{t:g}_before"], row[f"r{t:g}_after"] = b[f"r{t:g}"], a[f"r{t:g}"]
                row[f"pull{t:g}_before"], row[f"pull{t:g}_after"] = b[f"pull{t:g}"], a[f"pull{t:g}"]
            for k in ("met_chi2ndof", "met_chi2ndof_low", "met_chi2ndof_high", "pt_chi2ndof"):
                row[f"{k}_before"], row[f"{k}_after"] = b[k], a[k]
            row["M3_gain"] = abs(1 - b[f"r{RT:g}"]) - abs(1 - a[f"r{RT:g}"])
            row["M3_met_chi2ndof_gain"] = b["met_chi2ndof"] - a["met_chi2ndof"]
            rank_rows.append(row)
            if f == "+".join(FLAVS):   # plot: the flavour-combined panel of each jet category
                labels = [f"[{e[i]:.3g},{e[i + 1]:.3g})" for i in range(nb - 1)] + ["missing"]
                x = np.arange(nb)
                fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
                for t in THR:
                    R, Re = Rs[t]
                    ax.errorbar(x, R, yerr=Re, fmt="o-", ms=4, label=f"MET > {t:g} (overall {b[f'r{t:g}']:.3f})")
                ax.axhline(1, color="gray", ls="--")
                ax.set_ylabel(r"$f_\gamma / f_Z$ (MET > t)")
                ax.set_ylim(0, 2)
                ax.legend(fontsize=11, title=f"{jet} {f}, {var}", title_fontsize=11)
                for h, lab, ls in ((hg / hg.sum(), r"$\gamma$+jets, all MET", "-"), (hz / hz.sum(), "Z, all MET", "-"),
                                   (hgt / max(hgt.sum(), 1e-30), rf"$\gamma$+jets, MET > {RT:g}", "--"),
                                   (hzt / max(hzt.sum(), 1e-30), f"Z, MET > {RT:g}", "--")):
                    bx.step(x, h, where="mid", ls=ls, label=lab)
                bx.set_ylabel("fraction")
                bx.legend(fontsize=11)
                bx.set_xticks(x)
                bx.set_xticklabels(labels, rotation=60, ha="right", fontsize=9)
                fig.text(0.01, 0.005, f"M3 trial: r{RT:g} {b[f'r{RT:g}']:.4f} -> {a[f'r{RT:g}']:.4f}, MET chi2/ndof "
                         f"{b['met_chi2ndof']:.2f} -> {a['met_chi2ndof']:.2f}, pT chi2/ndof {b['pt_chi2ndof']:.2f} -> {a['pt_chi2ndof']:.2f}", fontsize=10)
                fig.tight_layout()
                d = OUT / "variables" / jet
                d.mkdir(exist_ok=True)
                fig.savefig(d / f"{var}.pdf")
                plt.close(fig)
        note(f"scanned {var}")

    # side-only variables (M1 only)
    for var, side in [(v, "Z") for v in ZONLY] + [(v, "gamma") for v in GONLY]:
        for (jet, f), (gi, gw, zi, zw) in panels.items():
            if side == "Z":
                x, w, met = dy[var].to_numpy(float)[zi], zw, ZMET[zi]
            else:
                x, w, met = gmc[var].to_numpy(float)[gi], gw, GMET[gi]
            e = wquantile_edges(x, w, H["n_quantile_bins"])
            if e is None or not np.isfinite(x).any():
                continue
            nb = len(e)
            i = bin_index(x, e)
            row = {"jet": jet, "flavour": f, "variable": var, "side": side, "nbins": nb - 1}
            for t in THR:
                fs, es, _ = frac_per_bin(i, nb, met, w, t)
                ng, _ = tail(GMET[gi], gw, t)
                nz, _ = tail(ZMET[zi], zw, t)
                other = ng / gw.sum() if side == "Z" else nz / zw.sum()
                R = (np.divide(other, fs, out=np.full(nb, np.nan), where=fs > 0) if side == "Z" else fs / other)
                Re = np.abs(R) * np.divide(es, fs, out=np.full(nb, np.nan), where=fs > 0)
                c2, nd = chi2_flat(R, Re, before[(jet, f)][f"r{t:g}"])
                row[f"M1_chi2ndof_t{t:g}"] = c2 / nd if nd else np.nan
                row[f"R_t{t:g}_min"], row[f"R_t{t:g}_max"] = float(np.nanmin(R)), float(np.nanmax(R))
            side_rows.append(row)

    rank = pd.DataFrame(rank_rows)
    rank.to_csv(OUT / "ranking_all.csv", index=False)
    pd.DataFrame(side_rows).to_csv(OUT / "side_only.csv", index=False)
    md = ["# High-MET closure scan: ranking per panel", "",
          f"Sequence {SEQ}; trial region {H['trial_region']}; ranking by the M3 gain in |1 - r(MET > {RT:g})| "
          "(r = N_gamma / N_Z); M1 chi2/ndof of R(X) against the overall ratio; M2 population / response = share of "
          f"(F_gamma - F_Z) / F_Z at MET > {RT:g}.", ""]
    cols = ["variable", "group", "M3_gain", f"r{RT:g}_before", f"r{RT:g}_after", f"pull{RT:g}_before", f"pull{RT:g}_after",
            "met_chi2ndof_high_before", "met_chi2ndof_high_after", "met_chi2ndof_low_before", "met_chi2ndof_low_after", "pt_chi2ndof_after", f"M1_chi2ndof_t{RT:g}",
            "M2_shape_chi2ndof_all", f"M2_shape_chi2ndof_met{RT:g}", "M2_population_rel", "M2_response_rel"]
    for (jet, f), r in rank.groupby(["jet", "flavour"], sort=False):
        r = r.sort_values("M3_gain", ascending=False)
        r.to_csv(OUT / f"ranking_{jet}_{f}.csv", index=False)
        md += [f"## {jet} {f}", "", r[cols].head(15).to_markdown(index=False, floatfmt=".4g"), ""]
    (OUT / "ranking.md").write_text("\n".join(md) + "\n")
    consistency(rank, ["variable"], "consistency_m3", f"Consistency, M3 trial SF (trial region {H['trial_region']})")


if args.lowmet_sf_check:
    note(f"lowmet_sf_check: trial region {H['trial_region']}, {len(SHARED)} variables; M4 and maps skipped")
    (OUT / "log_scan.txt").write_text("\n".join(log) + "\n")
    raise SystemExit(0)


# ---------------------------------------------------------------- M4: trial cuts (option A), weights re-derived
CS = H["cut_scan"]
STEPS = job.sequences[SEQ]
ZLOW = {}   # MC-weight Z rows (run_weights: dilepton_select without closure = with MET < met_split) per (jet, flav)
for jet in set(CS["categories"]) | set(job.subcategories()):   # inclusive is weighted per category (never derived on it)
    for f in FLAVS:
        ZLOW[(jet, f)] = job.dilepton_select(dy, f, jet).index.to_numpy()
WCOLS = ["PV_npvsGood", "abseta", "boson_pt", "weight"]


def frame(src, idx):
    return pd.DataFrame({c: src[c].to_numpy()[idx] for c in WCOLS})


def redo(jet, gkeep, zkeep):
    """MC weights re-derived on the kept rows (gkeep: bool over gmc, zkeep: bool over dy), then the closure panels."""
    res = {}
    gi = np.flatnonzero(P.jet_category(gmc, jet) & gkeep)
    per = {}

    def derive(j, f):   # MC weights of one jet category on the kept rows
        gj = np.flatnonzero(P.jet_category(gmc, j) & gkeep)
        zl = ZLOW[(j, f)]
        return job.derive_weights(frame(gmc, gj[GMET[gj] < job.split]), frame(dy, zl[zkeep[zl]]), "mc", STEPS)

    for f in FLAVS:
        if jet == job.COMBINED:   # never derived on the inclusive sample: each photon with its own category's weights
            wg = np.zeros(len(gi))
            for j in job.subcategories():
                m = P.jet_category(gmc, j)[gi]
                wg[m] = job.apply_weights(frame(gmc, gi[m]), derive(j, f))
        else:
            wg = job.apply_weights(frame(gmc, gi), derive(jet, f))
        zi = panels[(jet, f)][2]
        zi = zi[zkeep[zi]]
        per[f] = (gi, wg, zi, dy["weight"].to_numpy()[zi])
        res[f] = closure_numbers(jet, *per[f])
    comb = tuple(np.concatenate([per[f][k] for f in FLAVS]) for k in range(4))
    res["+".join(FLAVS)] = closure_numbers(jet, *comb)
    return res


# the re-derivation must reproduce the stored weights without a cut
for jet in CS["categories"]:
    r0 = redo(jet, np.ones(len(gmc), bool), np.ones(len(dy), bool))
    for f, b in r0.items():
        # weights re-derived from the float32 frames (the stored ones from the closure's float64): |a - b| within
        # 1e-4 relative + 1e-3 absolute (the latter for near-zero statistics such as the pT chi2/ndof ~0.1)
        dev = {k: abs(b[k] - before[(jet, f)][k]) / (1e-4 * abs(before[(jet, f)][k]) + 1e-3) for k in before[(jet, f)]
               if np.isfinite(b[k]) and np.isfinite(before[(jet, f)][k])}
        kmax = max(dev, key=dev.get)
        ok = dev[kmax] <= 1 and all(np.isfinite(b[k]) == np.isfinite(before[(jet, f)][k]) for k in before[(jet, f)])
        note(f"{'OK ' if ok else 'BAD'} M4 re-derived weights reproduce the closure, {jet} {f}: r{RT:g} {b[f'r{RT:g}']:.6f} vs "
             f"{before[(jet, f)][f'r{RT:g}']:.6f}; worst {kmax}: {b[kmax]:.6g} vs {before[(jet, f)][kmax]:.6g} ({dev[kmax]:.2f} of tolerance)")
        if not ok and not args.test:
            raise SystemExit("M4 weight re-derivation does not reproduce the stored MC weights; stopping")

cut_rows = []
for var in SHARED:
    gx, zx = gmc[var].to_numpy(float), dy[var].to_numpy(float)
    for jet in CS["categories"]:
        gi, gw, zi, zw = panels[(jet, "+".join(FLAVS))]
        e = wquantile_edges(np.concatenate([gx[gi], zx[zi]]), np.concatenate([gw, zw]), H["n_quantile_bins"])
        if e is None:
            continue
        cuts = [(f"{var} < {c:.4g}", gx < c, zx < c, "<", c) for c in e[1:-1]] + [(f"{var} >= {c:.4g}", gx >= c, zx >= c, ">=", c) for c in e[1:-1]]
        mfrac = zw[~np.isfinite(zx[zi])].sum() / zw.sum()
        if 0.01 < mfrac < 0.99:
            cuts += [(f"{var} exists", np.isfinite(gx), np.isfinite(zx), "exists", np.nan),
                     (f"{var} missing", ~np.isfinite(gx), ~np.isfinite(zx), "missing", np.nan)]
        zjet = np.zeros(len(dy), bool)
        zjet[zi] = True
        for name, gk, zk, op, cval in cuts:
            keep_z = zw[zk[zi]].sum() / zw.sum()
            keep_g = gw[gk[gi]].sum() / gw.sum()
            if keep_z < CS["min_keep_z"]:
                continue
            res = redo(jet, gk, zk)
            for f, a in res.items():
                b = before[(jet, f)]
                row = {"jet": jet, "flavour": f, "cut": name, "variable": var, "group": GROUP[var], "op": op, "value": cval,
                       "keep_Z": keep_z, "keep_gamma": keep_g, "gain": abs(1 - b[f"r{RT:g}"]) - abs(1 - a[f"r{RT:g}"])}
                for k in [f"r{t:g}" for t in THR] + [f"pull{t:g}" for t in THR] + ["met_chi2ndof_high", "met_chi2ndof_low", "pt_chi2ndof"]:
                    row[f"{k}_before"], row[f"{k}_after"] = b[k], a[k]
                cut_rows.append(row)
    note(f"M4 cuts scanned {var}")
cuts_df = pd.DataFrame(cut_rows)
cuts_df.to_csv(OUT / "cut_scan_all.csv", index=False)
md = ["# M4 trial cuts (option A): ranking", "",
      f"Cut on gamma+jets and Z, MC weights ({SEQ}) re-derived, closure redone. gain = |1 - r{RT:g}| before - after "
      f"(r = N_gamma / N_Z above MET {RT:g}); keep_Z / keep_gamma = kept weighted fraction; cuts keeping < {CS['min_keep_z']} of Z skipped.", ""]
ccols = ["cut", "group", "keep_Z", "keep_gamma", "gain", f"r{RT:g}_before", f"r{RT:g}_after", f"pull{RT:g}_before",
         f"pull{RT:g}_after", "pull50_after", "pull150_after", "met_chi2ndof_high_before", "met_chi2ndof_high_after",
         "met_chi2ndof_low_before", "met_chi2ndof_low_after", "pt_chi2ndof_after"]
if len(cuts_df):
    for (jet, f), r in cuts_df.groupby(["jet", "flavour"], sort=False):
        r = r.assign(absp=r[f"pull{RT:g}_after"].abs()).sort_values("absp")
        r.drop(columns="absp").to_csv(OUT / f"cut_scan_{jet}_{f}.csv", index=False)
        md += [f"## {jet} {f} (sorted by |pull{RT:g}| after the cut)", "", r[ccols].head(20).to_markdown(index=False, floatfmt=".4g"), ""]
(OUT / "cut_scan.md").write_text("\n".join(md) + "\n")
consistency(cuts_df, ["cut", "variable"], "consistency_m4", "Consistency, M4 trial cuts (weights re-derived)")


# ---------------------------------------------------------------- pairs of single cuts (consistency.pairs)
def cut_mask(x, op, c):
    return {"<": lambda: x < c, ">=": lambda: x >= c, "exists": lambda: np.isfinite(x), "missing": lambda: ~np.isfinite(x)}[op]()


if CONS is not None and CONS.get("pairs") and len(cuts_df):
    PR, T = CONS["pairs"], [float(t) for t in CONS["thresholds"]]
    excl = set(CONS.get("exclude", []))
    single = cuts_df[(cuts_df["jet"] == "inclusive") & ~cuts_df["variable"].isin(excl)].copy()
    single["worst"] = np.nanmax(np.column_stack([single[f"pull{t:g}_after"].abs().fillna(np.inf) for t in T]), axis=1)
    pool = []
    for f in CONS["flavours"]:
        best = single[single["flavour"] == f].sort_values("worst").drop_duplicates("variable")   # best cut per variable
        for _, r in best.head(PR["top_per_flavour"]).iterrows():
            if r["cut"] not in [p["cut"] for p in pool]:
                pool.append({"cut": r["cut"], "variable": r["variable"], "group": r["group"], "op": r["op"], "value": r["value"]})
    note(f"pair pool ({len(pool)} cuts): {[p['cut'] for p in pool]}")
    gi_inc, gw_inc, zi_inc, zw_inc = panels[("inclusive", "+".join(FLAVS))]
    pair_rows = []
    from itertools import combinations
    for A, B in combinations(pool, 2):
        if A["variable"] == B["variable"]:
            continue
        gk = cut_mask(gmc[A["variable"]].to_numpy(float), A["op"], A["value"]) & cut_mask(gmc[B["variable"]].to_numpy(float), B["op"], B["value"])
        zk = cut_mask(dy[A["variable"]].to_numpy(float), A["op"], A["value"]) & cut_mask(dy[B["variable"]].to_numpy(float), B["op"], B["value"])
        keep_z, keep_g = zw_inc[zk[zi_inc]].sum() / zw_inc.sum(), gw_inc[gk[gi_inc]].sum() / gw_inc.sum()
        if keep_z < PR["min_keep_z"]:
            continue
        for f, a in redo("inclusive", gk, zk).items():
            b = before[("inclusive", f)]
            row = {"jet": "inclusive", "flavour": f, "cut": f"{A['cut']} & {B['cut']}", "variable": f"{A['variable']} & {B['variable']}",
                   "group": "met" if "met" in (A["group"], B["group"]) else f"{A['group']}+{B['group']}", "keep_Z": keep_z, "keep_gamma": keep_g}
            for k in [f"r{t:g}" for t in THR] + [f"pull{t:g}" for t in THR] + ["met_chi2ndof_high", "met_chi2ndof_low", "pt_chi2ndof"]:
                row[f"{k}_before"], row[f"{k}_after"] = b[k], a[k]
            pair_rows.append(row)
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(OUT / "cut_pairs_all.csv", index=False)
    note(f"pairs scanned: {len(pairs_df) // max(len(FLAVS) + 1, 1)}")
    consistency(pairs_df, ["cut", "variable"], "consistency_pairs", "Consistency, pairs of M4 cuts (weights re-derived)")


# ---------------------------------------------------------------- correlation maps
def wcorr(df, w):
    X = df.to_numpy(float)
    n = X.shape[1]
    C = np.full((n, n), np.nan)
    fin = np.isfinite(X)
    for i in range(n):
        for j in range(i, n):
            m = fin[:, i] & fin[:, j]
            if m.sum() < 3:
                continue
            ww, a, b_ = w[m], X[m, i], X[m, j]
            sw = ww.sum()
            ma, mb = (ww * a).sum() / sw, (ww * b_).sum() / sw
            va, vb = (ww * (a - ma) ** 2).sum() / sw, (ww * (b_ - mb) ** 2).sum() / sw
            if va > 0 and vb > 0:
                C[i, j] = C[j, i] = (ww * (a - ma) * (b_ - mb)).sum() / sw / np.sqrt(va * vb)
    return pd.DataFrame(C, index=df.columns, columns=df.columns)


def heat(C, title, path, vmax=1.0, fs=6):
    n = len(C)
    fig, ax = plt.subplots(figsize=(max(8, 0.28 * n + 4), max(7, 0.28 * n + 3)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")   # not defined (side-only variable on the other side, or too few events)
    im = ax.imshow(C.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(C.columns, rotation=90, fontsize=fs)
    ax.set_yticklabels(C.index, fontsize=fs)
    ax.set_title(title, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


METC = job.met_col
inc = "+".join(FLAVS)
gi, _, zi, zw = panels[("inclusive", inc)]
gi0 = panels[("inclusive", FLAVS[0])][0]
gws = sum(panels[("inclusive", f)][1] for f in FLAVS)          # same gamma rows in every flavour panel
corr_vars = [METC] + [v for v in SHARED if v != METC]
ALLV = corr_vars + ZONLY + GONLY   # the same variable order in every map (side-only rows empty on the other side)
score = pd.Series(0.0, index=corr_vars)
mats = {}
for cut in H["correlation_cuts"]:
    mg, mz = GMET[gi0] > cut, ZMET[zi] > cut
    Cz = wcorr(dy[corr_vars + ZONLY].iloc[zi[mz]], zw[mz]).reindex(index=ALLV, columns=ALLV)
    Cg = wcorr(gmc[corr_vars + GONLY].iloc[gi0[mg]], gws[mg]).reindex(index=ALLV, columns=ALLV)
    D = Cg - Cz
    for name, C in (("dy", Cz), ("gjets", Cg), ("diff", D)):
        C.to_csv(OUT / f"corr_{name}_met{cut:g}.csv")
    tag = f"MET > {cut:g}, inclusive"
    heat(Cz, f"DY MC (mumu+ee), {tag}: {mz.sum()} events, sum w {zw[mz].sum():.4g}", OUT / f"corr_dy_met{cut:g}.pdf")
    heat(Cg, rf"$\gamma$+jets MC ({SEQ} weights), {tag}: {mg.sum()} events, sum w {gws[mg].sum():.4g}", OUT / f"corr_gjets_met{cut:g}.pdf")
    heat(D, rf"$\gamma$+jets $-$ DY correlation, {tag}", OUT / f"corr_diff_met{cut:g}.pdf")
    mats[cut] = (Cz, Cg, D)
    s = pd.concat([Cz.loc[corr_vars, METC].abs(), Cg.loc[corr_vars, METC].abs(), D.loc[corr_vars, corr_vars].abs().max(axis=1)], axis=1).max(axis=1)
    score = np.maximum(score, s.fillna(0.0))
    note(f"correlation maps MET > {cut:g}: DY {mz.sum()} events, gamma+jets {mg.sum()} events")
top24 = set(score.drop(METC).sort_values(ascending=False).index[:24])
top = [METC] + [v for v in corr_vars if v in top24]   # in the shared order, not by score
for cut, (Cz, Cg, D) in mats.items():
    fig, axs = plt.subplots(1, 3, figsize=(30, 10))
    for ax, C, ttl in zip(axs, (Cz.loc[top, top], Cg.loc[top, top], D.loc[top, top]), ("DY MC", r"$\gamma$+jets MC", r"$\gamma - $DY")):
        im = ax.imshow(C.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(top)))
        ax.set_yticks(range(len(top)))
        ax.set_xticklabels(top, rotation=90, fontsize=9)
        ax.set_yticklabels(top, fontsize=9)
        ax.set_title(f"{ttl}, MET > {cut:g}, inclusive", fontsize=13)
    fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    fig.savefig(OUT / f"corr_top25_met{cut:g}.pdf", bbox_inches="tight")
    plt.close(fig)
note(f"top-25 correlation variables: {top}")
(OUT / "log_scan.txt").write_text("\n".join(log) + "\n")
note(f"outputs in {OUT}")
