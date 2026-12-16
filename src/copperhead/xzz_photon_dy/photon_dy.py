#!/usr/bin/env python3
"""XZZ2l2nu data-based DY estimate from the single-photon CR: control plots, photon -> Z weights, MC closure.

  plots        photon-CR data vs MC per jet category (MC scaled to data per trigger window at
               MET < met_split, jet-inclusive), the reweighting inputs: low-MET photon vs low-MET
               dilepton (data - non-DY MC) Nvtx, |eta|, pT, unit-normalized, per flavour x jet category,
               and the low-MET CR control plots (dilepton and photon, data vs MC, MET < met_split)
  lowmetcr     only the low-MET CR control plots
  weights      photon -> Z weights per flavour x jet category, for each sequence in reweighting.sequences
               (AN2016 Nvtx -> pT, AN2020 Nvtx -> |eta| -> pT; Nvtx unit-normalized, pol1 fit; |eta|
               unit-normalized, barrel; pT absolute). Derived twice: on data (photon data vs dilepton
               data - non-DY MC) and on MC (gamma+jets vs DY, bare MC weights). Never derived on the
               jet-inclusive sample: there each photon takes the weights of its own jet category
  closure      gamma+jets MC with the MC weights vs DY MC, per flavour x jet category and flavour-combined;
               chi2/ndof, K-S, bias pad and the AN2016 Sec. 8.1-like MET-threshold scan
  closure_inv  closure plots with the ratio pad Z / gamma+jets
  closure_diff closure plots with the lower pad DY - gamma+jets and gamma+jets - DY (events per bin)
  lowmet       dilepton data vs non-DY MC + DY from weighted photon data at MET < met_split
  compare      side-by-side table of the reweighting sequences (closure and low-MET data metrics)
  nvtxfit      Nvtx ratio + pol1 fit plots from the stored weights

MET variation (--variation, config `variations` / `met_variations`): the MET / MT / blinding / min dphi(jet, MET)
columns of the estimate. The CR quantities stay on PuppiMET: photon-CR control plots, per-window k and the
low-MET CR plots are made with the PuppiMET min dphi column and only in the puppi variation.
Dilepton DATA is only ever read with <blinding MET> < met_split (low-MET CR); the closure uses MC only.
Outputs: <dilepton Stage1>/stage1_output/<year>/photon_dy_weights_closure/<variation>/, next to f1_0.
Settings: configs/xzz2l2nu_photon_dy.yaml; documentation: docs/XZZ2l2nu_PhotonDY.md.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.photon_dy <command> --year 2018 --variation pf
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml

REPO = next(p for p in Path(__file__).resolve().parents if (p / "run_stage1.py").exists())
sys.path.insert(0, str(REPO))
from modules.sample_config import get_sample_dict  # noqa: E402
from modules.selection import XZZ2L2NU_CATEGORIES, applyRegionCatCuts_XZZ2l2nu  # noqa: E402

DEFAULT_CONFIG = REPO / "configs" / "xzz2l2nu_photon_dy.yaml"
JET_CATS = ("vbf", "njet1", "njet0")

# Closure Z side: the low-MET CR cuts without the MET requirement (MC only). Registered for this
# process only, so the dilepton cuts stay those of modules/selection.py.
for _flav in ("mumu", "ee"):
    _base = {**XZZ2L2NU_CATEGORIES[f"2l2nu_lowmet_{_flav}"], "met": None}
    XZZ2L2NU_CATEGORIES[f"photonclosure_{_flav}"] = _base
    for _jc in JET_CATS:
        XZZ2L2NU_CATEGORIES[f"photonclosure_{_jc}_{_flav}"] = {**_base, "jet_category": _jc}


# ---------------------------------------------------------------- helpers
def edges_of(spec):
    if "edges" in spec:
        return np.asarray(spec["edges"], dtype=float)
    lo, hi, n = spec["linspace"]
    return np.linspace(lo, hi, int(n))


def hist(values, weights, edges, overflow=True):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if overflow:
        v = np.clip(v, edges[0], np.nextafter(edges[-1], -np.inf))
    h, _ = np.histogram(v, bins=edges, weights=w)
    h2, _ = np.histogram(v, bins=edges, weights=w * w)
    return h, h2


def load(path, columns, filt=None):
    """columns: names to read ('?name': optional); None reads every column."""
    files = sorted(glob.glob(f"{path}/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    dataset = ds.dataset(files, format="parquet")
    if columns is None:
        return dataset.to_table(filter=filt).to_pandas()
    names = set(dataset.schema.names)
    missing = [c for c in columns if c not in names and not c.startswith("?")]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}")
    cols = [c.lstrip("?") for c in columns if c.lstrip("?") in names]
    return dataset.to_table(columns=cols, filter=filt).to_pandas()


def processes(base, prefix):
    procs = sorted(p.name for p in Path(base).iterdir() if p.is_dir() and p.name.startswith(prefix))
    if not procs:
        raise FileNotFoundError(f"No Stage1 process starting with {prefix!r} under {base}")
    return procs


def jet_category(df, cat):
    """XZZ jet categories exactly as modules/selection.py (VBF centrality/CJV disabled there too)."""
    if cat == "inclusive":
        return np.ones(len(df), dtype=bool)
    has_jet30 = (df["jet1_pt_nominal"] > 30.0).fillna(False).to_numpy()
    vbf = (has_jet30 & (df["jet2_pt_nominal"] > 30.0).fillna(False).to_numpy()
           & (df["jj_dEta_nominal"] > 4.0).fillna(False).to_numpy()
           & (df["jj_mass_nominal"] > 500.0).fillna(False).to_numpy())
    return {"vbf": vbf, "njet1": has_jet30 & ~vbf, "njet0": ~has_jet30}[cat]


def ks_test(a, wa, b, wb):
    """Weighted two-sample K-S distance and asymptotic probability (effective sample sizes)."""
    from scipy.special import kolmogorov
    a, wa, b, wb = map(np.asarray, (a, wa, b, wb))
    x = np.concatenate([a, b])
    order = np.argsort(x, kind="mergesort")
    ca = np.cumsum(np.concatenate([wa, np.zeros_like(wb)])[order]) / wa.sum()
    cb = np.cumsum(np.concatenate([np.zeros_like(wa), wb])[order]) / wb.sum()
    d = float(np.max(np.abs(ca - cb)))
    na, nb = wa.sum() ** 2 / (wa ** 2).sum(), wb.sum() ** 2 / (wb ** 2).sum()
    ne = na * nb / (na + nb)
    return d, float(kolmogorov(d * np.sqrt(ne)))


def chi2_ndof(h1, e1, h2, e2):
    ok = (e1 + e2) > 0
    chi2 = float(np.sum((h1[ok] - h2[ok]) ** 2 / (e1[ok] + e2[ok])))
    return chi2, int(ok.sum())


def short_label(s):
    """Legend label without the flavour tag: 'DY MC (mumu)' -> 'DY MC', 'mumu: data - non-DY MC' -> 'data - non-DY MC'."""
    s = re.sub(r"\s*\((?:mumu\+ee|mumu|ee)\)", "", s)
    return re.sub(r"^(?:mumu\+ee|mumu|ee):\s*", "", s).strip()


def ratio_pad(rax, edges, num, num_w2, den, den_w2, num_label, den_label, color="black", band=True, legend=True,
              mask=None, markersize=None):
    """num/den ratio pad as in run_plotter (src/lib/histogram/plotting.py plotDataMC_compare): the point error
    is the statistical error of numerator and denominator in quadrature, r*sqrt((s_num/num)^2 + (s_den/den)^2),
    drawn where both are positive; the band is the denominator's Poisson interval around 1
    (hist.intervals.poisson_interval). num_w2 / den_w2: sums of squared weights. mask: bins left empty (blinding).
    A compact legend names both. Returns the ratio."""
    import mplhep as hep
    from hist.intervals import poisson_interval
    from matplotlib.patches import Patch
    num, den = np.asarray(num, float), np.asarray(den, float)
    nw2, dw2 = np.abs(np.asarray(num_w2, float)), np.abs(np.asarray(den_w2, float))
    both = (num > 0) & (den > 0)
    r, rerr = np.full_like(den, np.nan), np.zeros_like(den)
    r[both] = num[both] / den[both]
    rerr[both] = r[both] * np.sqrt(nw2[both] / num[both] ** 2 + dw2[both] / den[both] ** 2)
    if mask is not None:
        r[mask] = np.nan
    hep.histplot(r, bins=edges, yerr=rerr, histtype="errorbar", color=color, ax=rax,
                 **({"markersize": markersize} if markersize else {}))
    if band:
        dpos = den > 0
        w2 = np.zeros_like(den)
        w2[dpos] = dw2[dpos] / den[dpos] ** 2
        unc = np.full((2, den.size), np.nan)
        ok = dpos & (w2 > 0)
        if ok.any():
            unc[:, ok] = poisson_interval(np.ones(int(ok.sum())), w2[ok])
        unc[:, dpos & ~(w2 > 0)] = 1.0   # no spread: band collapses to 1
        if mask is not None:
            unc[:, mask] = np.nan
        # one patch per bin: with a single step="post" fill, a NaN bin (no denominator) also drops the bin before it
        for i in np.flatnonzero(np.isfinite(unc[0]) & np.isfinite(unc[1])):
            rax.fill_between(edges[i:i + 2], unc[0, i], unc[1, i], color="gray", alpha=0.4, lw=0)
    if legend:
        n, d = short_label(num_label), short_label(den_label)
        hs = [rax.errorbar([np.nan], [np.nan], yerr=[np.nan], fmt="o", color=color, ms=3)]
        labs = [f"stat. unc. ({n} $\\oplus$ {d})"]
        if band:
            hs.append(Patch(color="gray", alpha=0.4, lw=0)); labs.append(f"{d} stat. unc.")
        rax.legend(hs, labs, fontsize=8, ncol=2, frameon=False, loc="upper left", handletextpad=0.3, columnspacing=1.0,
                   borderaxespad=0.2)
    return r


def cms_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    plt.style.use(hep.style.CMS)
    return plt, hep


# ---------------------------------------------------------------- the analysis object
class PhotonDY:
    FROZEN_DPHI = "min_delta_phi_jet_MET"   # CR cuts stay on PuppiMET

    def __init__(self, year, config_path=DEFAULT_CONFIG, variation=None):
        os.chdir(REPO)
        self.year = year
        self.cfg = yaml.safe_load(open(config_path))
        self.config_path = config_path
        inputs = self.cfg["inputs"]
        self.inputs = {**{k: v for k, v in inputs.items() if k != "year_overrides"},
                       **(inputs.get("year_overrides") or {}).get(year, {})}   # e.g. 2018: HEM-veto productions
        self.closure_vars_by_jet = self.cfg["closure"].get("variables_by_jet") or {}   # per-category closure binning
        self.pbase = self.inputs["photon_stage1"].format(year=year)
        self.lbase = self.inputs["dilepton_stage1"].format(year=year)
        self.split = float(self.cfg["selection"]["met_split"])
        self.variations = self.cfg["variations"]
        self.variation = variation or self.variations[0]
        if self.variation not in self.variations:
            raise SystemExit(f"variation {self.variation!r} not in {self.variations}")
        V = self.cfg["met_variations"][self.variation]
        self.met_col, self.mt_col, self.blind_col, self.met_label = V["met"], V["mt"], V["blind"], V["label"]
        self.dphi_col = V["min_dphi"]   # min dphi(jet, MET) cut of the estimate: the variation's own column
        self.dy_mc_label = "DY MC"   # closure Z side: bare MC weights (gen x sigma x L), as the gamma+jets side
        self.mc_wregion = f"MET < {self.split:g}"
        self.extra_cols = list(dict.fromkeys([self.met_col, self.mt_col, self.blind_col, self.dphi_col, self.FROZEN_DPHI]))
        # outputs next to the dilepton Stage1 output it is derived from:
        # .../stage1_output/<year>/photon_dy_weights_closure/<variation> (event-level estimate: make_dy_sample.py)
        self.out = Path(self.lbase).parent / "photon_dy_weights_closure" / self.variation
        self.sequences = self.cfg["reweighting"]["sequences"]
        with open("configs/parameters/common/lumi.yaml") as f:
            self.lumi = round(yaml.safe_load(f)["integrated_lumis"][year] / 1000.0, 1)
        self.windows = self._windows()
        self.log = []

    def note(self, msg):
        print(msg, flush=True)
        self.log.append(msg)

    def provenance(self):
        """Snapshot of what an output directory was made from (written next to the outputs, never read back)."""
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return {"year": self.year, "variation": self.variation, "photon_stage1": self.pbase, "dilepton_stage1": self.lbase,
                "dilepton_sample_config": self.inputs["dilepton_sample_config"], "config": str(self.config_path),
                "git_commit": commit + ("-dirty" if dirty else ""), "config_snapshot": self.cfg}

    def _windows(self):
        from src.lib.get_parameters import getParametersForYr
        params = getParametersForYr("./configs/parameters/", self.year, analysis="XZZ2l2nu")
        self.photon_cfg = params["xzz_photon_cr"]   # photon selection switches (XZZ YAML)
        return params["xzz_photon_cr_triggers"]

    @staticmethod
    def jet_label(jet):
        return "inclusive (extra, not in AN2016)" if jet == "inclusive" else jet

    # ---------------- photon side
    PHOTON_COLS = ["PuppiMET_pt", "photon_pt", "photon_eta", "photon_trigger_window", "PV_npvsGood",
                   "njets_nominal", "MT_ZZ", "min_delta_phi_jet_MET", "nBtagMedium_nominal",
                   "jet1_pt_nominal", "jet2_pt_nominal", "jj_dEta_nominal", "jj_mass_nominal",
                   "dilepton_pt", "photon_pixelSeed", "photon_electronVeto", "wgt_nominal", "?fraction"]

    def photon_select(self, df, frozen=False):
        """Photon CR mirroring the XZZ CR cuts: pT(boson) > 55, b-tag veto (+ optional dphi), and the
        e->gamma vetoes on the selected photon when switched on in xzz2l2nu.yaml (AN2020 l.633-634).
        frozen: the CR definition (PuppiMET min dphi) instead of the estimate's dphi column."""
        keep = (df["dilepton_pt"] > 55.0) & (df["nBtagMedium_nominal"] == 0)
        dphi = self.cfg["selection"]["min_delta_phi_jet_met"]
        if dphi is not None:
            keep &= df[self.FROZEN_DPHI if frozen else self.dphi_col] > dphi
        keep = keep.fillna(False)
        if self.photon_cfg.get("pixel_seed_veto"):
            keep &= ~df["photon_pixelSeed"].fillna(True).astype(bool)
        if self.photon_cfg.get("electron_veto"):
            keep &= df["photon_electronVeto"].fillna(False).astype(bool)
        return df[keep].reset_index(drop=True)

    def load_photon(self, proc, bare=False, frozen=False, all_columns=False):
        """all_columns: every Stage1 column (event-level estimate sample); same selection and weight."""
        cols = list(dict.fromkeys(self.PHOTON_COLS + self.extra_cols))
        if bare:
            cols += self.cfg["closure"]["bare_weight_columns"]
        if all_columns:
            cols = None
        df = self.photon_select(load(f"{self.pbase}/{proc}", cols), frozen)
        if proc.startswith(self.cfg["photon_data_prefix"]):
            frac = df["fraction"] if "fraction" in df else 1.0
            df["weight"] = df["wgt_nominal"].fillna(0.0) / frac
        elif bare:
            df["weight"] = np.prod([df[c].to_numpy() for c in self.cfg["closure"]["bare_weight_columns"]], axis=0)
        else:
            df["weight"] = df["wgt_nominal"].fillna(0.0)
        df["abseta"] = df["photon_eta"].abs()
        df["boson_pt"] = df["photon_pt"]
        df["MET"], df["MT"] = df[self.met_col], df[self.mt_col]   # the estimate's MET variation
        df["process"] = proc
        return df

    def photon_data(self, frozen=False):
        return pd.concat([self.load_photon(p, frozen=frozen) for p in processes(self.pbase, self.cfg["photon_data_prefix"])],
                         ignore_index=True)

    def photon_mc_groups(self, bare=False, frozen=False):
        out = {}
        for label, prefixes in self.cfg["photon_groups"].items():
            procs = []
            excluded = self.cfg.get("exclude_processes") or {}
            for pre in prefixes:
                try:
                    found = processes(self.pbase, pre)
                except FileNotFoundError:
                    self.note(f"WARNING: no Stage1 output for photon group {label} prefix {pre}; group left empty")
                    continue
                for p in found:
                    if p in excluded:
                        self.note(f"EXCLUDED {p} from {label}: {excluded[p]}")
                    else:
                        procs.append(p)
            if procs:
                out[label] = pd.concat([self.load_photon(p, bare, frozen) for p in procs], ignore_index=True)
        return out

    # ---------------- dilepton side
    DILEPTON_COLS = ["is_mm", "is_ee", "is_em", "dilepton_mass", "dilepton_pt", "dilepton_eta",
                     "PuppiMET_pt", "nBtagMedium_nominal", "njets_nominal", "jet1_pt_nominal",
                     "jet2_pt_nominal", "jj_dEta_nominal", "jj_mass_nominal", "mu1_pt", "mu2_pt",
                     "el1_pt", "el2_pt", "PV_npvsGood", "MT_ZZ", "min_delta_phi_jet_MET",
                     "wgt_nominal", "?fraction", "?separate_wgt_zpt"]

    def dilepton_groups(self):
        sc = self.inputs["dilepton_sample_config"]
        groups = {}
        for section in ("data", "background"):
            for g, procs in get_sample_dict(sc, section, self.year).items():
                if g == "DYVBF":
                    continue
                g = "DATA" if section == "data" else g
                groups.setdefault(g, [])
                groups[g] += [p for p in procs if p not in groups[g]]
        return {g: p for g, p in groups.items() if p}

    def load_dilepton(self, proc, is_data, low_met_only, bare=False):
        cols = list(dict.fromkeys(self.DILEPTON_COLS + self.extra_cols))
        if bare:
            cols += self.cfg["closure"]["bare_weight_columns"]
        filt = ds.field("is_mm") | ds.field("is_ee")
        if is_data or low_met_only:  # blinding: dilepton data only below the MET split (variation's blinding MET)
            filt = filt & (ds.field(self.blind_col) < self.split)
        df = load(f"{self.lbase}/{proc}", cols, filt)
        if is_data:
            frac = df["fraction"] if "fraction" in df else 1.0
            df["weight"] = df["wgt_nominal"].fillna(0.0) / frac
        elif bare:
            df["weight"] = np.prod([df[c].to_numpy() for c in self.cfg["closure"]["bare_weight_columns"]], axis=0)
        else:
            zpt = df["separate_wgt_zpt"] if "separate_wgt_zpt" in df else 1.0
            df["weight"] = df["wgt_nominal"].fillna(0.0) / zpt
        df["abseta"] = df["dilepton_eta"].abs()
        df["boson_pt"] = df["dilepton_pt"]
        df["MET"], df["MT"] = df[self.met_col], df[self.mt_col]   # the estimate's MET variation
        return df

    def dilepton_select(self, df, flav, jet, closure=False, frozen=False):
        """closure: low-MET CR cuts without the MET cut; frozen: the low-MET CR itself (PuppiMET < split,
        PuppiMET min dphi); default (estimate): low-MET CR cuts with the variation's MET < split and dphi."""
        base = "2l2nu_lowmet" if frozen else "photonclosure"
        cat = f"{base}_{flav}" if jet == "inclusive" else f"{base}_{jet}_{flav}"
        sel = applyRegionCatCuts_XZZ2l2nu(df, cat, "z-window")
        if not (closure or frozen):
            sel = sel[sel["MET"] < self.split]
        dphi = self.cfg["selection"]["min_delta_phi_jet_met"]
        if dphi is not None:  # same SR cut as on the photon side
            sel = sel[(sel[self.FROZEN_DPHI if frozen else self.dphi_col] > dphi).fillna(False)]
        return sel

    # ---------------- control plots
    def window_scale_factors(self, data, mc_groups):
        lo = data["PuppiMET_pt"] < self.split
        nd = np.bincount(data.loc[lo, "photon_trigger_window"], weights=data.loc[lo, "weight"], minlength=len(self.windows))
        nm = np.zeros(len(self.windows))
        for df in mc_groups.values():
            m = df["PuppiMET_pt"] < self.split
            nm += np.bincount(df.loc[m, "photon_trigger_window"], weights=df.loc[m, "weight"], minlength=len(self.windows))
        k = np.divide(nd, nm, out=np.zeros_like(nd), where=nm > 0)
        rows = [{"window": i, "path": w[0], "pt_lo": w[1], "pt_hi": w[2], "data_lowMET": nd[i], "mc_lowMET": nm[i], "k": k[i]}
                for i, w in enumerate(self.windows)]
        return k, pd.DataFrame(rows)

    def stack_plot(self, var, spec, data, mc_groups, k, cat, out_path):
        plt, hep = cms_style()
        edges = edges_of(spec)
        fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        fig.subplots_adjust(hspace=0.08)
        hs, labels, mc_tot, mc_w2 = [], [], np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        for label, df in mc_groups.items():
            sel = df[jet_category(df, cat)]
            w = sel["weight"].to_numpy() * k[sel["photon_trigger_window"].to_numpy()]
            h, h2 = hist(sel[var], w, edges)
            hs.append(h); labels.append(label); mc_tot += h; mc_w2 += h2
        hep.histplot(hs, bins=edges, histtype="fill", stack=True, label=labels, ax=ax)
        dsel = data[jet_category(data, cat)]
        hd, hd2 = hist(dsel[var], dsel["weight"], edges)
        hep.histplot(hd, bins=edges, yerr=np.sqrt(hd2), histtype="errorbar", color="black", label="Data", ax=ax)
        if spec.get("log"):
            ax.set_yscale("log")
            ax.set_ylim(max(0.1, 0.5 * min(mc_tot[mc_tot > 0].min(initial=1), 1)), 50 * max(hd.max(), mc_tot.max()))
        else:
            ax.set_ylim(0, 1.6 * max(hd.max(), mc_tot.max()))
        ax.set_ylabel("Events / bin")
        ax.legend(title=f"photon CR, {cat}\nMC scaled per trigger window", fontsize=13, title_fontsize=13, ncol=2)
        hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
        ratio_pad(rax, edges, hd, hd2, mc_tot, mc_w2, "Data", "MC")
        rax.axhline(1, color="gray", ls="--")
        rax.set_ylim(*self.cfg["control_plots"]["ratio_range"])
        rax.set_xlim(edges[0], edges[-1])
        rax.set_ylabel("Data / MC")
        rax.set_xlabel(spec["xlabel"])
        fig.savefig(out_path)
        plt.close(fig)
        return {"data": float(hd.sum()), "mc": float(mc_tot.sum())}

    def compare_plot(self, edges, h_a, e_a, label_a, h_b, e_b, label_b, xlabel, title, out_path, log=False,
                     ratio_label=None, extra_text=None, normalize=True, ratio_range=(0.0, 2.0),
                     density=False, ratio_log=False, ratio_invert=False, diff=None):
        """ratio_invert: ratio pad label_a / label_b (points: both stat. in quadrature; band: label_b stat.).
        diff: "a_minus_b" / "b_minus_a" replaces the ratio pad by the difference in events per bin, error
        sqrt(sumw2_a + sumw2_b), zero line, no band, linear axis with symmetric auto limits; ratio_label is the y label."""
        plt, hep = cms_style()
        if normalize:
            sa, sb = h_a.sum(), h_b.sum()
            h_a, e_a = h_a / sa, e_a / sa ** 2
            h_b, e_b = h_b / sb, e_b / sb ** 2
        if density:  # per unit of x, so unequal bins keep the shape
            wid = np.diff(edges)
            h_a, e_a, h_b, e_b = h_a / wid, e_a / wid ** 2, h_b / wid, e_b / wid ** 2
        fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        fig.subplots_adjust(hspace=0.08)
        hep.histplot(h_a, bins=edges, yerr=np.sqrt(np.abs(e_a)), histtype="fill", alpha=0.5, label=label_a, ax=ax)
        hep.histplot(h_b, bins=edges, yerr=np.sqrt(np.abs(e_b)), histtype="errorbar", color="black", label=label_b, ax=ax)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.45 * max(np.nanmax(h_a), np.nanmax(h_b)))
        ylabel = "Unit-normalized" if normalize else "Events"
        ax.set_ylabel(ylabel + (" / unit" if density else " / bin"))
        ax.legend(title=title, fontsize=13, title_fontsize=13)
        if extra_text:
            ax.text(0.03, 0.95, extra_text, transform=ax.transAxes, va="top", fontsize=13)
        hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
        if diff:
            d = (h_a - h_b) if diff == "a_minus_b" else (h_b - h_a)
            de = np.sqrt(np.abs(e_a) + np.abs(e_b))
            hep.histplot(d, bins=edges, yerr=de, histtype="errorbar", color="black", ax=rax)
            rax.axhline(0, color="gray", ls="--")
            lim = 1.15 * np.nanmax(np.abs(d) + de) if np.isfinite(d).any() else 1.0
            rax.set_ylim(-lim, lim)
            rax.set_xlim(edges[0], edges[-1])
            rax.set_ylabel(ratio_label, fontsize=14)
            rax.set_xlabel(xlabel)
            fig.savefig(out_path)
            plt.close(fig)
            return
        if ratio_invert:
            ratio_pad(rax, edges, h_a, e_a, h_b, e_b, label_a, label_b)
        else:
            ratio_pad(rax, edges, h_b, e_b, h_a, e_a, label_b, label_a)
        rax.axhline(1, color="gray", ls="--")
        if ratio_log:
            rax.set_yscale("log")
            rax.set_ylim(0.03, 30)
        else:
            rax.set_ylim(*ratio_range)
        rax.set_xlim(edges[0], edges[-1])
        rax.set_ylabel(ratio_label or (f"{label_a} / {label_b}" if ratio_invert else f"{label_b} / {label_a}"), fontsize=14)
        rax.set_xlabel(xlabel)
        fig.savefig(out_path)
        plt.close(fig)

    def run_plots(self):
        out = self.out / "control_plots"
        out.mkdir(parents=True, exist_ok=True)
        # reweighting inputs (estimate: the variation's MET and dphi): low-MET photon data vs low-MET dilepton data - non-DY MC
        self.run_reweight_inputs(self.photon_data(), out)
        if self.variation != "puppi":
            self.note("frozen CR control plots (PuppiMET) are made in the puppi variation only")
            return
        data = self.photon_data(frozen=True)
        mc = self.photon_mc_groups(frozen=True)
        self.note(f"photon CR: data {len(data)} events; MC groups " + ", ".join(f"{k}: {len(v)}" for k, v in mc.items()))
        k, ktab = self.window_scale_factors(data, mc)
        ktab.to_csv(out / "trigger_window_scale_factors.csv", index=False)
        self.note("per-window MC scale factors (data/MC at MET < %g, jet-inclusive):\n%s" % (self.split, ktab.to_string(index=False)))
        yields = []
        for cat in self.cfg["selection"]["jet_categories"]:
            for var, spec in self.cfg["control_plots"]["variables"].items():
                y = self.stack_plot(var, spec, data, mc, k, cat, out / f"photonCR_{cat}_{var}.pdf")
                if var == "PuppiMET_pt":
                    yields.append({"category": cat, **y})
        pd.DataFrame(yields).to_csv(out / "photonCR_yields.csv", index=False)
        # the low-MET CR control plots belong to the control-plot step
        self.run_lowmetcr(data, mc, k)

    # ---------------- low-MET CR control plots (MET < met_split), data vs stacked MC, before any reweighting
    def lowmet_variables(self):
        """Binning of the low-MET CR plots: (dilepton variables, photon variables)."""
        cp = self.cfg["control_plots"]["variables"]
        met = {"linspace": [0, self.split, 21], "log": True, "xlabel": "$p_T^{miss}$ [GeV]"}
        mt = {"edges": [0, 50, 100, 150, 200, 250, 300, 400, 600], "log": True, "xlabel": "$m_T$ [GeV]"}
        dil = {"PuppiMET_pt": met,
               "boson_pt": {"edges": self.cfg["reweighting"]["pt_edges"], "log": True, "xlabel": "$p_T^{ll}$ [GeV]"},
               "dilepton_eta": {"linspace": [-2.5, 2.5, 26], "log": False, "xlabel": r"$\eta^{ll}$"},
               "dilepton_mass": {"linspace": [76, 106, 31], "log": False, "xlabel": "$m_{ll}$ [GeV]"},
               "PV_npvsGood": cp["PV_npvsGood"], "njets_nominal": cp["njets_nominal"], "MT_ZZ": mt,
               "min_delta_phi_jet_MET": cp["min_delta_phi_jet_MET"]}
        pho = {**cp, "PuppiMET_pt": met, "MT_ZZ": mt}
        return dil, pho

    def simple_stack(self, spec, data, mc, title, path):
        """Data (values, weights) vs stacked MC {label: (values, weights)}, largest MC on top."""
        plt, hep = cms_style()
        edges = edges_of(spec)
        fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        fig.subplots_adjust(hspace=0.08)
        hs, labels = [], []
        tot, tot2 = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        for label, (v, w) in mc.items():
            h, h2 = hist(v, w, edges)
            hs.append(h); labels.append(label); tot += h; tot2 += h2
        order = np.argsort([h.sum() for h in hs])
        hep.histplot([hs[i] for i in order], bins=edges, histtype="fill", stack=True,
                     label=[labels[i] for i in order], ax=ax)
        hd, hd2 = hist(data[0], data[1], edges)
        hep.histplot(hd, bins=edges, yerr=np.sqrt(hd2), histtype="errorbar", color="black", label="Data", ax=ax)
        top = max(hd.max(), tot.max())
        if spec.get("log"):
            ax.set_yscale("log")
            ax.set_ylim(max(0.1, 0.5 * tot[tot > 0].min(initial=1)), 100 * top)
        else:
            ax.set_ylim(0, 1.7 * top)
        ax.set_ylabel("Events / bin")
        ax.legend(title=title, fontsize=12, title_fontsize=12, ncol=2)
        hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
        ratio_pad(rax, edges, hd, hd2, tot, tot2, "Data", "MC")
        rax.axhline(1, color="gray", ls="--")
        rax.set_ylim(*self.cfg["control_plots"]["ratio_range"])
        rax.set_xlim(edges[0], edges[-1])
        rax.set_ylabel("Data / MC")
        rax.set_xlabel(spec["xlabel"])
        fig.savefig(path)
        plt.close(fig)

    def run_lowmetcr(self, pdata=None, pmc=None, k=None):
        """(a) dilepton low-MET CR (2l2nu_lowmet_* + dphi, as dilepton_select) per flavour x jet category,
        MC nominal weights without Z-pT; (b) photon CR at MET < met_split per jet category, MC x per-window k.
        Outputs: control_plots/lowMET_CR/{lowMETCR_*, photonCR_lowMET_*}.pdf and lowMET_CR_yields.csv."""
        out = self.out / "control_plots" / "lowMET_CR"
        out.mkdir(parents=True, exist_ok=True)
        split = self.split
        dil_vars, pho_vars = self.lowmet_variables()
        rows = []
        # (a) dilepton
        frames = {}
        for g, procs in self.dilepton_groups().items():
            frames[g] = pd.concat([self.load_dilepton(p, g == "DATA", low_met_only=True) for p in procs], ignore_index=True)
            frames[g] = frames[g][frames[g]["PuppiMET_pt"] < split]   # frozen CR: PuppiMET
            self.note(f"dilepton {g}: {len(procs)} processes, {len(frames[g])} rows (MET < {split:g})")
        for flav in self.cfg["selection"]["flavours"]:
            for jet in self.cfg["selection"]["jet_categories"]:
                sel = {g: self.dilepton_select(df, flav, jet, frozen=True) for g, df in frames.items()}
                d = sel.pop("DATA")
                mc = {g: x for g, x in sel.items() if len(x)}
                y = {"region": "dilepton", "flavour": flav, "jet": jet, "data": d["weight"].sum(),
                     **{g: x["weight"].sum() for g, x in mc.items()}}
                y["mc_total"] = sum(x["weight"].sum() for x in mc.values())
                y["data_over_mc"] = y["data"] / y["mc_total"]
                rows.append(y)
                title = f"low-MET CR ($p_T^{{miss}}$ < {split:g}), {flav}, {jet}\n$\\Delta\\phi$(j, MET) > 0.5, no Z-$p_T$ wgt"
                for var, spec in dil_vars.items():
                    self.simple_stack(spec, (d[var], d["weight"]), {g: (x[var], x["weight"]) for g, x in mc.items()},
                                      title, out / f"lowMETCR_{flav}_{jet}_{var}.pdf")
        del frames
        # (b) photon
        if self.variation != "puppi":
            raise SystemExit("the frozen low-MET CR plots are made in the puppi variation only")
        if pdata is None:
            pdata, pmc = self.photon_data(frozen=True), self.photon_mc_groups(frozen=True)
            k, _ = self.window_scale_factors(pdata, pmc)
        pdata = pdata[pdata["PuppiMET_pt"] < split]
        pmc = {g: df[df["PuppiMET_pt"] < split] for g, df in pmc.items()}
        for jet in self.cfg["selection"]["jet_categories"]:
            d = pdata[jet_category(pdata, jet)]
            mc = {}
            for g, df in pmc.items():
                x = df[jet_category(df, jet)]
                mc[g] = (x, x["weight"].to_numpy() * k[x["photon_trigger_window"].to_numpy()])
            y = {"region": "photon", "flavour": "-", "jet": jet, "data": d["weight"].sum(),
                 **{g: w.sum() for g, (_, w) in mc.items()}}
            y["mc_total"] = sum(w.sum() for _, w in mc.values())
            y["data_over_mc"] = y["data"] / y["mc_total"]
            rows.append(y)
            title = f"photon CR, $p_T^{{miss}}$ < {split:g}, {jet}\nMC scaled per trigger window"
            for var, spec in pho_vars.items():
                self.simple_stack(spec, (d[var], d["weight"]), {g: (x[var], w) for g, (x, w) in mc.items()},
                                  title, out / f"photonCR_lowMET_{jet}_{var}.pdf")
        tab = pd.DataFrame(rows)
        tab.to_csv(out / "lowMET_CR_yields.csv", index=False)
        with pd.option_context("display.width", 250):
            self.note("low-MET CR yields:\n" + tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    def low_met_z_sides(self):
        """{(flav, jet): DataFrame of low-MET dilepton data and non-DY MC (MC weights negated)}."""
        groups = self.dilepton_groups()
        frames = []
        for g, procs in groups.items():
            if g == "DY":
                continue
            for p in procs:
                df = self.load_dilepton(p, g == "DATA", low_met_only=True)
                if g != "DATA":
                    df["weight"] = -df["weight"]   # data - non-DY MC
                df["group"] = g
                frames.append(df)
        alll = pd.concat(frames, ignore_index=True)
        out = {}
        for flav in self.cfg["selection"]["flavours"]:
            for jet in self.cfg["selection"]["jet_categories"]:
                out[(flav, jet)] = self.dilepton_select(alll, flav, jet)
        return out

    def run_reweight_inputs(self, data, out):
        rw = self.cfg["reweighting"]
        zsides = self.low_met_z_sides()
        g_low = data[data["MET"] < self.split]
        purity = []
        for (flav, jet), z in zsides.items():
            gsel = g_low[jet_category(g_low, jet)]
            zd = z[z["group"] == "DATA"]["weight"].sum()
            purity.append({"flavour": flav, "jet": jet, "data": zd, "nonDY_mc": -z[z["group"] != "DATA"]["weight"].sum(),
                           "dy_purity_est": z["weight"].sum() / zd if zd else np.nan, "photons_lowMET": gsel["weight"].sum()})
            barrel = rw["abseta_edges"][-1]
            purity[-1]["z_barrel_fraction"] = z.loc[z["abseta"] < barrel, "weight"].sum() / z["weight"].sum()
            for var, edges, xl in (("PV_npvsGood", edges_of(rw["nvtx_edges"]), "$N_{vtx}$"),
                                   ("abseta", np.asarray(rw["abseta_edges"]), f"$|\\eta^{{boson}}|$ (Z: barrel only, {purity[-1]['z_barrel_fraction']:.0%} of Z)"),
                                   ("boson_pt", np.asarray(rw["pt_edges"]), "$p_T^{boson}$ [GeV]")):
                zz = z[z["abseta"] < barrel] if var == "abseta" else z
                hz, ez = hist(zz[var], zz["weight"], edges, overflow=(var != "abseta"))
                hg, eg = hist(gsel[var], gsel["weight"], edges)
                self.compare_plot(edges, hz, ez, f"{flav}: data $-$ non-DY MC", hg, eg, "photon data",
                                  xl, f"MET < {self.split:g}, {jet}", out / f"reweight_input_{flav}_{jet}_{var}.pdf",
                                  log=(var == "boson_pt"), ratio_label=r"$\gamma$ / Z",
                                  density=(var != "PV_npvsGood"), ratio_log=(var == "boson_pt"))
        pd.DataFrame(purity).to_csv(out / "lowMET_dilepton_purity.csv", index=False)
        self.note("low-MET dilepton sample (data - non-DY MC):\n" + pd.DataFrame(purity).to_string(index=False))

    # ---------------- weights
    def derive_weights(self, g, z, tag, steps=("nvtx", "abseta", "pt")):
        """g, z: photon and Z frames (PV_npvsGood, abseta, boson_pt, weight). Returns weight dict.
        steps: the reweighting sequence, derived in this order, each on the photon weights after the
        previous steps. nvtx: pol1 fit to the unit-normalized ratio; abseta: unit-normalized, barrel
        (Z restricted to the same range); pt: absolute (all Z |eta|). A shape step derived after pt is
        rescaled so the weighted photon total stays equal to N_Z. A step left out has weight 1. All
        factors are stored, so apply_weights (a product) is the same for every sequence."""
        rw = self.cfg["reweighting"]
        ve, ee, pe = edges_of(rw["nvtx_edges"]), np.asarray(rw["abseta_edges"]), np.asarray(rw["pt_edges"])
        lo, hi = rw["nvtx_fit_range"]
        centers = 0.5 * (ve[1:] + ve[:-1])
        flags = []
        gw = g["weight"].to_numpy().astype(float)
        a, b = 1.0, 0.0
        ratio = rerr = np.zeros(len(ve) - 1)
        w_eta_bins = np.ones(len(ee) - 1)
        w_pt_bins = np.ones(len(pe) - 1)
        pt_err = np.zeros(len(pe) - 1)
        idx_e = np.clip(np.digitize(g["abseta"], ee) - 1, 0, len(ee) - 2)
        idx_p = np.clip(np.digitize(g["boson_pt"], pe) - 1, 0, len(pe) - 2)
        pt_done = False
        for step in steps:
            if step == "nvtx":
                hz, ez = hist(z["PV_npvsGood"], z["weight"], ve)
                hg, eg = hist(g["PV_npvsGood"], gw, ve)
                nz, ng = hz / hz.sum(), hg / hg.sum()
                ratio = np.divide(nz, ng, out=np.zeros_like(nz), where=ng > 0)
                rerr = np.sqrt(np.divide(ez / hz.sum() ** 2, ng ** 2, out=np.zeros_like(nz), where=ng > 0)
                               + np.divide(nz ** 2 * eg / hg.sum() ** 2, ng ** 4, out=np.zeros_like(nz), where=ng > 0))
                fit = (centers >= lo) & (centers <= hi) & (ng > 0) & (rerr > 0)
                b, a = np.polyfit(centers[fit], ratio[fit], 1, w=1.0 / rerr[fit])
                f = np.clip(a + b * np.clip(g["PV_npvsGood"].to_numpy(float), lo, hi), 0.0, None)
                if pt_done:  # keep the absolute normalization set by the pt step
                    c = gw.sum() / (gw * f).sum()
                    a, b, f = a * c, b * c, f * c
                    ratio, rerr = ratio * c, rerr * c   # stored points stay on the stored line
                gw = gw * f
            elif step == "abseta":
                zb = z[z["abseta"] < ee[-1]]
                hz_e, _ = hist(zb["abseta"], zb["weight"], ee)
                hg_e, _ = hist(g["abseta"], gw, ee)
                w_eta_bins = np.divide(hz_e / hz_e.sum(), hg_e / hg_e.sum(), out=np.zeros_like(hz_e), where=hg_e > 0)
                if pt_done:
                    w_eta_bins = w_eta_bins * gw.sum() / (gw * w_eta_bins[idx_e]).sum()
                gw = gw * w_eta_bins[idx_e]
            elif step == "pt":
                hz_p, ez_p = hist(z["boson_pt"], z["weight"], pe, overflow=rw["pt_overflow_in_last_bin"])
                hg_p, eg_p = hist(g["boson_pt"], gw, pe, overflow=rw["pt_overflow_in_last_bin"])
                w_pt_bins = np.divide(hz_p, hg_p, out=np.zeros_like(hz_p), where=hg_p > 0)
                for i in range(len(pe) - 1):
                    if hz_p[i] <= 0 or hg_p[i] <= 0:
                        flags.append(f"pT bin [{pe[i]}, {pe[i+1]}): Z={hz_p[i]:.3g}, gamma={hg_p[i]:.3g} -> weight {max(w_pt_bins[i], 0):.3g}")
                w_pt_bins = np.clip(w_pt_bins, 0.0, None)
                pt_err = np.sqrt(np.divide(ez_p, hg_p ** 2, out=np.zeros_like(hz_p), where=hg_p > 0)
                                 + np.divide(hz_p ** 2 * eg_p, hg_p ** 4, out=np.zeros_like(hz_p), where=hg_p > 0))
                gw = gw * w_pt_bins[idx_p]
                pt_done = True
            else:
                raise ValueError(f"unknown reweighting step {step!r}")
        return {"tag": tag, "steps": list(steps), "nvtx_pol1": {"a": float(a), "b": float(b), "fit_range": [lo, hi]},
                "nvtx_points": {"centers": centers.tolist(), "ratio": np.asarray(ratio).tolist(), "err": np.asarray(rerr).tolist()},
                "abseta_edges": ee.tolist(), "abseta_weights": w_eta_bins.tolist(),
                "pt_edges": pe.tolist(), "pt_weights": w_pt_bins.tolist(), "pt_weight_errors": pt_err.tolist(),
                "flags": flags}

    @staticmethod
    def apply_weights(df, W):
        if "composite" in W:   # inclusive: each photon takes the weights of its own jet category
            w = np.zeros(len(df))
            for jet, Wj in W["composite"].items():
                m = jet_category(df, jet)
                w[m] = PhotonDY.apply_weights(df[m], Wj)
            return w
        a, b = W["nvtx_pol1"]["a"], W["nvtx_pol1"]["b"]
        lo, hi = W["nvtx_pol1"]["fit_range"]
        wv = np.clip(a + b * np.clip(df["PV_npvsGood"].to_numpy(float), lo, hi), 0.0, None)
        ee, pe = np.asarray(W["abseta_edges"]), np.asarray(W["pt_edges"])
        we = np.asarray(W["abseta_weights"])[np.clip(np.digitize(df["abseta"], ee) - 1, 0, len(ee) - 2)]
        wp = np.asarray(W["pt_weights"])[np.clip(np.digitize(df["boson_pt"], pe) - 1, 0, len(pe) - 2)]
        return df["weight"].to_numpy() * wv * we * wp

    def weight_plots(self, Ws, out, tag, steps):
        plt, hep = cms_style()
        for key, title, xl in (("abseta", "|eta|", r"$|\eta|$"), ("pt", "pT", "$p_T^{boson}$ [GeV]")):   # Nvtx: nvtx_fit_plots
            if key not in steps:
                continue
            fig, ax = plt.subplots()
            for (flav, jet), W in Ws.items():
                e = np.asarray(W[f"{key}_edges"]); w = np.asarray(W[f"{key}_weights"])
                ax.stairs(w, e, label=f"{flav} {jet}")
            if key == "pt":
                ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(xl); ax.set_ylabel("weight")
            ax.legend(fontsize=10, ncol=2, title=f"{tag} weights: {title}", title_fontsize=12)
            hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
            fig.savefig(out / f"weights_{tag}_{key}.pdf")
            plt.close(fig)

    @staticmethod
    def nvtx_fit_summary(W):
        """Stored Nvtx ratio points, pol1 and its chi2 over the fitted points (fit range, err > 0)."""
        P, F = W["nvtx_points"], W["nvtx_pol1"]
        c, r, e = (np.asarray(P[k], float) for k in ("centers", "ratio", "err"))
        lo, hi = F["fit_range"]
        fit = (c >= lo) & (c <= hi) & (e > 0)
        chi2 = float((((r - (F["a"] + F["b"] * c)) / np.where(fit, e, 1.0))[fit] ** 2).sum())
        return c, r, e, fit, F["a"], F["b"], lo, hi, chi2, int(fit.sum()) - 2

    def nvtx_fit_plots(self, results, out, seq):
        """Binned photon->Z Nvtx ratios that the pol1 is fitted to, data and MC weight sets on the same axes,
        with the fit line: solid inside the fit range, dashed (the clamped weight actually applied) outside.
        One PDF per flavour x jet and a summary page. Points shown only where the ratio is positive
        (as plotDataMC_compare); the error bars are the propagated ratio errors used in the fit."""
        plt, hep = cms_style()
        out = out / "nvtx_fit"
        out.mkdir(parents=True, exist_ok=True)
        ve = edges_of(self.cfg["reweighting"]["nvtx_edges"])
        style = {"data": ("black", "o", -0.3, r"data: Z (data $-$ non-DY MC) / $\gamma$ data"),
                 "mc": ("tab:red", "s", 0.3, rf"MC: {self.dy_mc_label} / $\gamma$+jets MC")}
        keys = [k for k in results.get("data", results.get("mc", {}))]
        rows = []

        def draw(ax, key, small):
            for tag in ("data", "mc"):
                if key not in results.get(tag, {}):
                    continue
                col, mk, dx, lab = style[tag]
                c, r, e, fit, a, b, lo, hi, chi2, ndof = self.nvtx_fit_summary(results[tag][key])
                rows.append({"sequence": seq, "category": key, "weights": tag, "a": a, "b": b,
                             "chi2": chi2, "ndof": ndof, "fit_lo": lo, "fit_hi": hi})
                show = (r > 0) & (e > 0)
                ax.errorbar(c[show] + dx, r[show], yerr=e[show], fmt=mk, ms=2.5 if small else 4, color=col, lw=1,
                            label=None if small else lab)
                xin = np.linspace(lo, hi, 50)
                ax.plot(xin, a + b * xin, color=col, lw=1.5,
                        label=None if small else rf"pol1: {a:.3f} {b:+.4f}$\,N_{{vtx}}$, $\chi^2$/ndof = {chi2 / ndof:.2f}")
                ax.plot([ve[0], lo], [a + b * lo] * 2, color=col, lw=1.2, ls="--")
                ax.plot([hi, ve[-1]], [a + b * hi] * 2, color=col, lw=1.2, ls="--")
                for x in (lo, hi):
                    ax.axvline(x, color="grey", lw=0.8, ls=":")
            ax.axhline(1.0, color="grey", lw=0.8)
            ax.set_xlim(ve[0], ve[-1])
            ax.set_ylim(0, 2.0 if small else 2.6)   # same range in every category; headroom for the legend

        for key in keys:
            flav, jet = key.split("_", 1)
            fig, ax = plt.subplots()
            draw(ax, key, small=False)
            ax.set_xlabel("$N_{vtx}$")
            ax.set_ylabel(r"unit-normalised Z / $\gamma$")
            h, l = ax.get_legend_handles_labels()   # matplotlib lists lines first: reorder to points, fit per weight set
            order = [i for t in range(len(h) // 2) for i in (len(h) // 2 + t, t)]
            ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=11, loc="upper left",
                      title=f"{seq}, {flav}, {self.jet_label(jet)}, MET < {self.split:g}", title_fontsize=12)
            hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
            fig.savefig(out / f"nvtx_fit_{key}.pdf")
            plt.close(fig)
        flavs = list(dict.fromkeys(k.split("_", 1)[0] for k in keys))
        jets = list(dict.fromkeys(k.split("_", 1)[1] for k in keys))
        fig, axs = plt.subplots(len(flavs), len(jets), figsize=(6 * len(jets), 5 * len(flavs)), squeeze=False, sharex=True)
        for i, flav in enumerate(flavs):
            for j, jet in enumerate(jets):
                ax = axs[i][j]
                if f"{flav}_{jet}" in keys:
                    draw(ax, f"{flav}_{jet}", small=True)
                ax.set_title(f"{flav} {jet}", fontsize=16)
                ax.tick_params(labelsize=12)
                if i == len(flavs) - 1:
                    ax.set_xlabel("$N_{vtx}$", fontsize=16)
        axs[0][0].plot([], [], "ko-", label="data weights")
        axs[0][0].plot([], [], "s-", color="tab:red", label="MC weights")
        axs[0][0].legend(fontsize=12, loc="upper left")
        fig.suptitle(f"Nvtx ratio and pol1 fit, {seq}, MET < {self.split:g}", fontsize=18)
        fig.tight_layout()
        fig.savefig(out / "nvtx_fit_summary.pdf")
        plt.close(fig)
        rows = [dict(t) for t in {tuple(r.items()) for r in rows}]   # summary page repeats the rows
        tab = pd.DataFrame(rows).sort_values(["category", "weights"])
        tab.to_csv(out / "nvtx_fit_params.csv", index=False)
        return tab

    def run_nvtxfit(self):
        """Nvtx fit plots from the stored photon_to_z_weights.json (no re-derivation). Checks that a pol1
        refit of the stored points reproduces the stored a, b."""
        for seq, steps in self.sequences.items():
            path = self.out / "weights" / seq / "photon_to_z_weights.json"
            if "nvtx" not in steps or not path.exists():
                continue
            J = json.load(open(path))
            for tag in ("data", "mc"):
                for key, W in J.get(tag, {}).items():
                    c, r, e, fit, a, b, *_ = self.nvtx_fit_summary(W)
                    b2, a2 = np.polyfit(c[fit], r[fit], 1, w=1.0 / e[fit])
                    if not np.allclose([a2, b2], [a, b], rtol=1e-6, atol=1e-9):
                        self.note(f"WARNING [{seq} {tag} {key}] refit of stored points ({a2:.5g}, {b2:.5g}) != stored pol1 "
                                  f"({a:.5g}, {b:.5g})")
            tab = self.nvtx_fit_plots({t: J[t] for t in ("data", "mc") if t in J}, path.parent, seq)
            self.note(f"--- {seq}: Nvtx fit plots in {path.parent / 'nvtx_fit'}\n{tab.to_string(index=False)}")

    def run_weights(self):
        # (a) data weights (for the DY estimate): photon data vs dilepton data - non-DY MC
        data = self.photon_data()
        g_low = data[data["MET"] < self.split]
        zsides = self.low_met_z_sides()
        # (b) MC weights (closure): gamma+jets MC vs DY MC, both with bare MC weights
        gmc = pd.concat([self.load_photon(p, bare=True) for p in processes(self.pbase, self.cfg["photon_closure_mc_prefix"])],
                        ignore_index=True)
        gmc_low = gmc[gmc["MET"] < self.split]
        dy = pd.concat([self.load_dilepton(p, False, low_met_only=True, bare=True)
                        for p in self.dilepton_groups()[self.cfg["dilepton_closure_mc_group"]]], ignore_index=True)
        zmc = {(f, j): self.dilepton_select(dy, f, j)
               for f in self.cfg["selection"]["flavours"] for j in self.cfg["selection"]["jet_categories"]}
        for seq, steps in self.sequences.items():
            self.note(f"--- sequence {seq}: {' -> '.join(steps)}")
            self._weights_one(seq, steps, (("data", g_low, zsides), ("mc", gmc_low, zmc)))

    def _weights_one(self, seq, steps, sides):
        out = self.out / "weights" / seq
        out.mkdir(parents=True, exist_ok=True)
        results = {}
        for tag, gside, zs in sides:
            Ws = {}
            for flav in self.cfg["selection"]["flavours"]:
                for jet in self.subcategories():   # never derived on the inclusive sample (combine_inclusive)
                    W = self.derive_weights(gside[jet_category(gside, jet)], zs[(flav, jet)], tag, steps)
                    Ws[(flav, jet)] = W
                    for f in W["flags"]:
                        self.note(f"[{seq} {tag} {flav} {jet}] {f}")
            Wall = self.combine_inclusive({f"{f}_{j}": W for (f, j), W in Ws.items()})
            for flav in self.cfg["selection"]["flavours"]:
                for jet in self.cfg["selection"]["jet_categories"]:
                    g = gside[jet_category(gside, jet)]
                    z = zs[(flav, jet)]
                    W = Wall[f"{flav}_{jet}"]
                    # validation: low-MET distributions after the weights
                    wg = self.apply_weights(g, W)
                    barrel = self.cfg["reweighting"]["abseta_edges"][-1]
                    for var, edges, xl in (("PV_npvsGood", edges_of(self.cfg["reweighting"]["nvtx_edges"]), "$N_{vtx}$"),
                                           ("abseta", np.asarray(self.cfg["reweighting"]["abseta_edges"]), r"$|\eta^{boson}|$ (Z: barrel only; shapes)"),
                                           ("boson_pt", np.asarray(self.cfg["reweighting"]["pt_edges"]), "$p_T^{boson}$ [GeV]")):
                        zz = z[z["abseta"] < barrel] if var == "abseta" else z
                        hz, ez = hist(zz[var], zz["weight"], edges, overflow=(var != "abseta"))
                        hg, eg = hist(g[var], wg, edges)
                        self.compare_plot(edges, hz, ez, f"Z ({flav})" if tag == "data" else f"{self.dy_mc_label} ({flav})", hg, eg, r"weighted $\gamma$", xl,
                                          f"{seq} {tag} weights, {self.mc_wregion if tag == 'mc' else f'MET < {self.split:g}'}, {self.jet_label(jet)}",
                                          out / f"after_{tag}_{flav}_{jet}_{var}.pdf", log=(var == "boson_pt"),
                                          normalize=(var == "abseta"), density=(var != "PV_npvsGood"),
                                          ratio_label=r"$\gamma$ / Z")
            results[tag] = {f"{f}_{j}": W for (f, j), W in Ws.items()}
            self.weight_plots(Ws, out, tag, steps)
        with open(out / "photon_to_z_weights.json", "w") as f:
            json.dump({"year": self.year, "config": str(self.config_path), "met_split": self.split,
                       "sequence": seq, "steps": list(steps),
                       "inclusive": "not derived: each photon takes its own jet category's weights (load_weights)",
                       **results}, f, indent=1)
        if "nvtx" in steps:
            self.nvtx_fit_plots(results, out, seq)
        self.note(f"weights written to {out / 'photon_to_z_weights.json'}")

    def load_weights(self, seq, tag):
        return self.combine_inclusive(json.load(open(self.out / "weights" / seq / "photon_to_z_weights.json"))[tag])

    COMBINED = "inclusive"

    def subcategories(self):
        return [j for j in self.cfg["selection"]["jet_categories"] if j != self.COMBINED]

    def combine_inclusive(self, Ws):
        """{flav_jet: W} -> same with every <flav>_inclusive = composite of that flavour's jet categories, i.e. each
        photon takes its own category's weights. The weights are NEVER derived on the inclusive sample (a separate
        inclusive reweighting is bad practice for this estimate); an inclusive entry found in a JSON is dropped here."""
        out = {k: v for k, v in Ws.items() if not k.endswith(f"_{self.COMBINED}")}
        for flav in self.cfg["selection"]["flavours"]:
            out[f"{flav}_{self.COMBINED}"] = {"composite": {j: out[f"{flav}_{j}"] for j in self.subcategories()}}
        return out

    def derive_category_weights(self, gfun, zfun, flav, jet, tag, steps):
        """Weights of one (flav, jet) for tools that re-derive them; inclusive = composite of the jet categories
        (never derived on the inclusive sample). gfun(jet), zfun(flav, jet): photon and Z frames of one category."""
        if jet == self.COMBINED:
            return {"composite": {j: self.derive_weights(gfun(j), zfun(flav, j), tag, steps) for j in self.subcategories()}}
        return self.derive_weights(gfun(jet), zfun(flav, jet), tag, steps)

    # ---------------- low-MET data validation (dilepton data only at MET < met_split)
    def run_lowmet(self):
        """Dilepton data vs non-DY MC + DY predicted from weighted photon data, MET < met_split.

        The totals and the pT spectrum match by construction (data weights); the shapes in MET,
        MT and balance inside MET < met_split are the test. No genuine-MET subtraction on the
        photon side here (its share below the MET split is small)."""
        data = self.photon_data()
        g_low = data[data["MET"] < self.split].copy()
        g_low["balance"] = g_low["MET"] / g_low["boson_pt"]
        zsides = self.low_met_z_sides()
        variables = {
            "MET": {"linspace": [0, self.split, 21], "xlabel": f"$p_T^{{miss}}$ ({self.met_label}) [GeV]", "log": True},
            "MT": {"edges": [0, 50, 100, 150, 200, 250, 300, 400, 600], "xlabel": f"$m_T$ ({self.met_label}) [GeV]", "log": True},
            "balance": {"linspace": [0, 2, 21], "xlabel": "$p_T^{miss}/p_T^{boson}$", "log": True},
        }
        for seq in self.sequences:
            self._lowmet_one(seq, self.load_weights(seq, "data"), g_low, zsides, variables)

    def _lowmet_one(self, seq, W, g_low, zsides, variables):
        out = self.out / "lowmet_validation" / seq
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        plt, hep = cms_style()
        for (flav, jet), z in zsides.items():
            z = z.copy()
            z["balance"] = z["MET"] / z["boson_pt"]
            g = g_low[jet_category(g_low, jet)]
            wg = self.apply_weights(g, W[f"{flav}_{jet}"])
            zd, zn = z[z["group"] == "DATA"], z[z["group"] != "DATA"]
            for var, spec in variables.items():
                edges = edges_of(spec)
                hd, hd2 = hist(zd[var], zd["weight"], edges)
                hn, hn2 = hist(zn[var], -zn["weight"], edges)
                hg, hg2 = hist(g[var], wg, edges)
                tot, tot2 = hn + hg, hn2 + hg2
                fig, (ax, rax) = plt.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
                fig.subplots_adjust(hspace=0.08)
                hep.histplot([hn, hg], bins=edges, histtype="fill", stack=True,
                             label=["non-DY MC", r"DY from weighted $\gamma$ data"], ax=ax)
                hep.histplot(hd, bins=edges, yerr=np.sqrt(hd2), histtype="errorbar", color="black", label=f"Data ({flav})", ax=ax)
                if spec["log"]:
                    ax.set_yscale("log")
                ax.set_ylabel("Events / bin")
                ax.legend(title=f"{seq} weights, MET < {self.split:g}, {self.jet_label(jet)}", fontsize=13, title_fontsize=13)
                hep.cms.label(data=True, loc=0, text="Private Work", com=13, lumi=self.lumi, ax=ax)
                ratio_pad(rax, edges, hd, hd2, tot, tot2, "Data", "pred.")
                rax.axhline(1, color="gray", ls="--"); rax.set_ylim(0, 2); rax.set_xlim(edges[0], edges[-1])
                rax.set_ylabel("Data / pred."); rax.set_xlabel(spec["xlabel"])
                fig.savefig(out / f"lowmet_{flav}_{jet}_{var}.pdf"); plt.close(fig)
                if var == "MET":
                    hi = edges[:-1] >= 50.0
                    rows.append({"flavour": flav, "jet": jet, "data": hd.sum(), "pred": tot.sum(),
                                 "data_MET50to100": hd[hi].sum(), "pred_MET50to100": tot[hi].sum(),
                                 "ratio_MET50to100": hd[hi].sum() / tot[hi].sum() if tot[hi].sum() else np.nan})
        tab = pd.DataFrame(rows)
        tab.to_csv(out / "lowmet_validation_yields.csv", index=False)
        self.note(f"[{seq}] low-MET data validation (data / [non-DY MC + weighted photon data]):\n" + tab.to_string(index=False))

    # ---------------- closure
    def run_closure(self):
        gmc = pd.concat([self.load_photon(p, bare=True) for p in processes(self.pbase, self.cfg["photon_closure_mc_prefix"])],
                        ignore_index=True)
        gmc["balance"] = gmc["MET"] / gmc["boson_pt"]
        dy = pd.concat([self.load_dilepton(p, False, low_met_only=False, bare=True)
                        for p in self.dilepton_groups()[self.cfg["dilepton_closure_mc_group"]]], ignore_index=True)
        dy["balance"] = dy["MET"] / dy["boson_pt"]
        for seq in self.sequences:
            W = self.load_weights(seq, "mc")
            for mode in self._closure_modes:
                self._closure_one(seq, W, gmc, dy, mode=mode)

    _closure_modes = (None,)
    # copies of the closure plots with another lower pad (same events, stored weights; csv files there are identical
    # copies of the closure ones; closure/<seq>/ is not touched): output dir <out>/<dir>/<seq>/ (next
    # to closure/, not inside it), lower-pad label, compare_plot args
    CLOSURE_MODES = {
        "inv": ("closure_ratio_Z_over_Gjets", r"Z / $\gamma$", {"ratio_invert": True}),
        "diff_zg": ("closure_diff_DY_minus_Gjets", r"DY $-$ $\gamma$ [events]", {"diff": "a_minus_b"}),
        "diff_gz": ("closure_diff_Gjets_minus_DY", r"$\gamma$ $-$ DY [events]", {"diff": "b_minus_a"}),
    }

    def run_closure_inv(self):
        """Closure plots with the ratio pad Z / gamma+jets (band: gamma+jets stat.)."""
        self._closure_modes = ("inv",)
        self.run_closure()

    def run_closure_diff(self):
        """Closure plots with the lower pad DY - gamma+jets and gamma+jets - DY (events per bin)."""
        self._closure_modes = ("diff_zg", "diff_gz")
        self.run_closure()

    def _closure_one(self, seq, W, gmc, dy, mode=None):
        mdir, mlabel, margs = self.CLOSURE_MODES[mode] if mode else ("closure", None, {})
        out = self.out / mdir / seq
        out.mkdir(parents=True, exist_ok=True)
        cl = self.cfg["closure"]
        summary, scan_rows, bin_rows = [], [], []   # bin_rows: per-bin counts
        thresholds = edges_of(cl["threshold_scan"])
        flavs = self.cfg["selection"]["flavours"]
        for jet in self.cfg["selection"]["jet_categories"]:
            per_flav = {}
            for flav in flavs:
                g = gmc[jet_category(gmc, jet)].copy()
                g["wpred"] = self.apply_weights(g, W[f"{flav}_{jet}"])
                z = self.dilepton_select(dy, flav, jet, closure=True)
                per_flav[flav] = (g, z)
            panels = [(f, *per_flav[f]) for f in flavs]
            panels.append(("+".join(flavs), pd.concat([per_flav[f][0] for f in flavs]), pd.concat([per_flav[f][1] for f in flavs])))
            for flav, g, z in panels:
                for var, spec in cl["variables"].items():
                    spec = self.closure_vars_by_jet.get(jet, {}).get(var, spec)
                    edges = edges_of(spec)
                    hz, ez = hist(z[var], z["weight"], edges)
                    hg, eg = hist(g[var], g["wpred"], edges)
                    bin_rows += [{"jet": jet, "flavour": flav, "variable": var, "lo": edges[i], "hi": edges[i + 1], "N_Z": hz[i], "N_gamma": hg[i]}
                                 for i in range(len(edges) - 1)]   # last bin includes overflow
                    chi2, nd = chi2_ndof(hz, ez, hg, eg)
                    d, p = ks_test(z[var].to_numpy(float), z["weight"].to_numpy(), g[var].to_numpy(float), g["wpred"].to_numpy())
                    txt = f"$\\chi^2$/ndof = {chi2:.1f}/{nd}\nK-S: D = {d:.3f}, p = {p:.2f}"
                    self.compare_plot(edges, hz, ez, f"{self.dy_mc_label} ({flav})", hg, eg, r"weighted $\gamma$+jets MC", spec["xlabel"],
                                      f"MC closure ({seq}), {self.jet_label(jet)}", out / f"closure_{flav}_{jet}_{var}.pdf", log=spec.get("log", False),
                                      normalize=False, ratio_label=mlabel or r"$\gamma$ / Z (bias)", extra_text=txt,
                                      ratio_range=cl["ratio_range"], **margs)
                    split_bin = np.searchsorted(edges, self.split)
                    summary.append({"jet": jet, "flavour": flav, "variable": var, "chi2": chi2, "ndof": nd, "ks_d": d, "ks_p": p,
                                    "N_Z": hz.sum(), "N_gamma": hg.sum(),
                                    "N_Z_highMET": hz[split_bin:].sum() if var == "MET" else np.nan,
                                    "N_gamma_highMET": hg[split_bin:].sum() if var == "MET" else np.nan})
                if "+" in flav:  # AN2016 Sec. 8.1-like threshold scan, flavour-combined
                    for t in thresholds:
                        mz, mg = z["MET"] > t, g["MET"] > t
                        nz, ng = z.loc[mz, "weight"].sum(), g.loc[mg, "wpred"].sum()
                        sz, sg = np.sqrt((z.loc[mz, "weight"] ** 2).sum()), np.sqrt((g.loc[mg, "wpred"] ** 2).sum())
                        rel = (nz - ng) / ng if ng else np.nan
                        err = np.sqrt(sz ** 2 / ng ** 2 + (nz * sg / ng ** 2) ** 2) if ng else np.nan
                        scan_rows.append({"jet": jet, "threshold": t, "N_Z": nz, "N_gamma": ng, "rel_diff": rel, "err": err})
        pd.DataFrame(summary).to_csv(out / "closure_summary.csv", index=False)
        pd.DataFrame(bin_rows).to_csv(out / "closure_bins.csv", index=False)
        scan = pd.DataFrame(scan_rows)
        scan.to_csv(out / "threshold_scan.csv", index=False)
        plt, hep = cms_style()
        fig, ax = plt.subplots()
        for jet, s in scan.groupby("jet", sort=False):
            ax.errorbar(s["threshold"], s["rel_diff"], yerr=s["err"], fmt="o-", ms=4, label=jet)
        ax.axhline(0, color="gray", ls="--")
        ax.set_xlabel("$p_T^{miss}$ threshold [GeV]"); ax.set_ylabel(r"$(N_Z - N_\gamma)/N_\gamma$")
        ax.set_ylim(-1, 1.5)
        ax.legend(title=f"MC closure ({seq}), " + "+".join(flavs), fontsize=13)
        hep.cms.label(data=False, loc=0, text="Simulation Private Work", com=13, ax=ax)
        fig.savefig(out / "threshold_scan.pdf")
        plt.close(fig)
        self.note(f"[{seq}] closure summary (MET = {self.met_col}):\n" + pd.DataFrame(summary).query("variable == 'MET'").to_string(index=False))

    # ---------------- sequence comparison (all sequences side by side)
    COMPARE_METRICS = {  # column: (label, distance from ideal used to flag the better sequence)
        "closure_gZ_highMET": ("MC closure gamma/Z, MET > split", lambda x: abs(x - 1.0)),
        "chi2ndof_MET": ("closure chi2/ndof, MET", abs),
        "ks_d_MET": ("closure K-S D, MET", abs),
        "chi2ndof_MT": ("closure chi2/ndof, MT", abs),
        "ks_d_MT": ("closure K-S D, MT", abs),
        "data_pred_MET50to100": ("data/pred, MET 50-100", lambda x: abs(x - 1.0)),
    }

    def run_compare(self):
        rows = []
        for seq in self.sequences:
            cs = pd.read_csv(self.out / "closure" / seq / "closure_summary.csv")
            lm = pd.read_csv(self.out / "lowmet_validation" / seq / "lowmet_validation_yields.csv")
            for (jet, flav), c in cs.groupby(["jet", "flavour"], sort=False):
                met = c[c["variable"] == "MET"].iloc[0]
                mt = c[c["variable"] == "MT"].iloc[0]
                lv = lm[(lm["jet"] == jet) & (lm["flavour"] == flav)]["ratio_MET50to100"]
                rows.append({"flavour": flav, "jet": jet, "sequence": seq,
                             "closure_gZ_highMET": met["N_gamma_highMET"] / met["N_Z_highMET"],
                             "chi2ndof_MET": met["chi2"] / met["ndof"], "ks_d_MET": met["ks_d"],
                             "chi2ndof_MT": mt["chi2"] / mt["ndof"], "ks_d_MT": mt["ks_d"],
                             "data_pred_MET50to100": lv.iloc[0] if len(lv) else np.nan})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.out / "sequence_comparison.csv", index=False)
        seqs = list(self.sequences)
        lines = [f"# Reweighting-sequence comparison ({self.year})", "",
                 "Sequences: " + "; ".join(f"**{k}** = {' -> '.join(v)}" for k, v in self.sequences.items()) + ".",
                 "Better value per metric in bold (closer to 1 for ratios, smaller for chi2/ndof and K-S D). "
                 "data/pred uses dilepton data at MET 50-100 (no flavour-combined panel).", ""]
        for col, (label, dist) in self.COMPARE_METRICS.items():
            lines += [f"## {label}", "", "| flavour | jet | " + " | ".join(seqs) + " |", "|---|---|" + "---|" * len(seqs)]
            for (flav, jet), t in tab.groupby(["flavour", "jet"], sort=False):
                vals = {r["sequence"]: r[col] for _, r in t.iterrows()}
                finite = {k: v for k, v in vals.items() if np.isfinite(v)}
                best = min(finite, key=lambda k: dist(finite[k])) if len(finite) > 1 else None
                cells = [("**%.3g**" if k == best else "%.3g") % vals[k] if np.isfinite(vals.get(k, np.nan)) else "-" for k in seqs]
                lines.append(f"| {flav} | {self.jet_label(jet)} | " + " | ".join(cells) + " |")
            lines.append("")
        (self.out / "sequence_comparison.md").write_text("\n".join(lines))
        self.note("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["plots", "lowmetcr", "weights", "closure", "closure_inv", "closure_diff", "lowmet", "compare", "nvtxfit", "all"])
    ap.add_argument("--year", default="2018")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--variation", default=None, help="MET variation (config `variations`; default: the first)")
    ap.add_argument("--sequences", nargs="*", default=None, help="nvtxfit only: reweighting sequences to plot (default all)")
    a = ap.parse_args()
    job = PhotonDY(a.year, a.config, a.variation)
    if a.sequences:
        job.sequences = {k: v for k, v in job.sequences.items() if k in a.sequences}
    steps = ["plots", "weights", "closure", "lowmet", "compare"] if a.command == "all" else [a.command]
    job.out.mkdir(parents=True, exist_ok=True)
    with open(job.out / "provenance.yaml", "w") as f:
        yaml.safe_dump(job.provenance(), f, sort_keys=False)
    for step in steps:
        job.note(f"===== {step} =====")
        getattr(job, f"run_{step}")()
        with open(job.out / f"log_{step}.txt", "w") as f:
            f.write("\n".join(job.log))
        job.log = []


if __name__ == "__main__":
    main()
