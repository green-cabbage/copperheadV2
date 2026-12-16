---
title: XZZ2l2nu Photon-CR DY Estimate
---

# XZZ2l2nu data-based DY estimate from the single-photon CR (Run 2 UL, NanoAODv15)

**Summary**

- Method: the instrumental-MET DY background is modelled by single-photon (γ+jets) events reweighted to the dilepton (Z) kinematics at low MET, per flavour (μμ, ee) and jet category (njet0, njet1, vbf), as in AN2016-325 Sec. 5 and AN2020-067 Sec. 7.4.
- Code: [src/copperhead/xzz_photon_dy/](../src/copperhead/xzz_photon_dy/); settings: [configs/xzz2l2nu_photon_dy.yaml](../configs/xzz2l2nu_photon_dy.yaml) only.
- Inputs: two Stage1 productions per year (dilepton and photon CR, [XZZ2l2nu_Stage1.md](XZZ2l2nu_Stage1.md)); 2018 uses the HEM-veto productions on both sides.
- Outputs: `<dilepton production>/stage1_output/<year>/photon_dy_weights_closure/<variation>/` (weights, closure, checks) and `photon_dy_estimate/<variation>/` (event-level estimate), next to `f1_0`.
- Blinding: dilepton data are read only with the variation's MET < 100 GeV (low-MET CR); everything above uses MC only (closure).
- Status: PF MET closes in MC (jet-inclusive γ/Z above 100 GeV 0.86–1.02, per category 0.73–1.31, all years); PuppiMET and DeepMET do not (inclusive γ/Z 1.4–4.5), see [Results](#results).

## Method

| Step | What | Where |
|---|---|---|
| Photon CR | one tight photon (cutBased ≥ 3), barrel (\|η\| < 1.4442), pixel-seed and electron vetoes, p<sub>T</sub>(γ) > 55 GeV, b-tag veto, min Δφ(jet, MET) > 0.5; one HLT photon path per p<sub>T</sub> window | `xzz_photon_cr`, `xzz_photon_cr_triggers` in `configs/parameters/XZZ2l2nu/` |
| Z side | low-MET CR cuts of `modules/selection.py` (`2l2nu_lowmet_*`) + min Δφ(jet, MET) > 0.5, MET < 100 GeV | `selection` |
| Jet categories | vbf (2 jets p<sub>T</sub> > 30, Δη<sub>jj</sub> > 4, m<sub>jj</sub> > 500), njet1 (jet p<sub>T</sub> > 30, not vbf), njet0; exhaustive and exclusive | `jet_category` in `photon_dy.py` |
| Weights | per flavour × jet category, at MET < 100: N<sub>vtx</sub> (unit-normalized ratio, pol1 fit) → [\|η\|, unit-normalized, barrel] → p<sub>T</sub> (absolute) | `reweighting` |
| Data weights | photon data vs dilepton data − non-DY MC | `weights` command |
| MC weights | γ+jets MC vs DY MC (bare MC weights: gen × σ × L) | `weights` command |
| MC closure | γ+jets MC × MC weights vs DY MC, all MET | `closure` command |
| Genuine-MET subtraction | non-γ+jets photon MC × L<sub>rec</sub>(path)/L (brilcalc) × the same weights, subtracted from the weighted photon data | `subtraction`, `stage_plots.py`, `lowmet_dy_estimate_plots.py` |

**Reweighting sequences** (`reweighting.sequences`; all are derived, `an2016` is the reference):

| Name | Steps | Source |
|---|---|---|
| `an2016` | N<sub>vtx</sub> → p<sub>T</sub> | AN2016-325 Sec. 5.2 |
| `an2020` | N<sub>vtx</sub> → \|η\| → p<sub>T</sub> | AN2020-067 Sec. 7.4 |
| `an2016_pt_nvtx` | p<sub>T</sub> → N<sub>vtx</sub> | other order allowed by the AN2016 text |

**N<sub>vtx</sub> weight**: ratio N<sub>Z</sub>/N<sub>γ</sub> (both unit-normalized) in 2-wide bins over [0, 80] (overflow in the last bin), error σ = √Σw² per side with the relative errors added in quadrature (as the run_plotter Data/MC ratio). pol1 χ² fit (weight 1/σ) to the bins with centre in [4, 64] and σ > 0. Applied per photon as max(0, a + b · clip(N<sub>vtx</sub>, 4, 64)): the line inside [4, 64], flat at its end values outside, never negative; no photon is dropped.

**Jet-inclusive category**: never reweighted on its own. Each photon takes the weights of its own jet category (`combine_inclusive`, `apply_weights` composite); a separate inclusive reweighting is bad practice for this estimate. The weights JSON therefore stores njet0 / njet1 / vbf only.

**MET variations** (`variations`, `--variation`): each sets the MET, MT, min Δφ(jet, MET) and blinding columns of the estimate.

| Variation | MET | min Δφ column | Note |
|---|---|---|---|
| `pf` (default) | `PFMET_pt` | `min_delta_phi_jet_PFMET` | the one that closes |
| `puppi` | `PuppiMET_pt` | `min_delta_phi_jet_MET` | also makes the photon-CR / low-MET CR control plots (CR quantities stay on PuppiMET) |
| `deepmet_res` | `DeepMETResolutionTune_pt` | `min_delta_phi_jet_DeepMETResolutionTune` | raw NanoAOD |
| `deepmet_resp` | `DeepMETResponseTune_pt` | `min_delta_phi_jet_DeepMETResponseTune` | raw NanoAOD |

## Running

From the repo root, in the project pixi environment (`.pixi/envs/default/bin/python`); local, no Dask. One command per year × variation; each step reads the previous step's outputs.

```bash
PY=.pixi/envs/default/bin/python
M=src.copperhead.xzz_photon_dy
for v in pf puppi deepmet_res deepmet_resp; do
  $PY -m $M.photon_dy weights     --year 2017 --variation $v   # data + MC weights, Nvtx fit plots
  $PY -m $M.photon_dy closure     --year 2017 --variation $v   # MC closure (ratio gamma / Z)
  $PY -m $M.photon_dy closure_inv --year 2017 --variation $v   # same, ratio Z / gamma
done
$PY -m $M.closure_checks --years 2017 --out closure_summary_2017.md
```

| Command | Output (under `photon_dy_weights_closure/<variation>/`) |
|---|---|
| `photon_dy plots` | `control_plots/`: reweighting inputs; photon-CR and low-MET CR data/MC (puppi only) |
| `photon_dy weights` | `weights/<seq>/photon_to_z_weights.json`, after-weight plots, `nvtx_fit/` |
| `photon_dy closure`, `closure_inv`, `closure_diff` | `closure/<seq>/` (`closure_summary.csv`, `threshold_scan.csv`, `closure_bins.csv`, plots), `closure_ratio_Z_over_Gjets/`, `closure_diff_*/` |
| `photon_dy lowmet` | `lowmet_validation/<seq>/`: dilepton data vs non-DY MC + weighted photon data, MET < 100 |
| `photon_dy compare` | `sequence_comparison.{csv,md}` (needs closure and lowmet) |
| `photon_dy nvtxfit` | `weights/<seq>/nvtx_fit/` redrawn from the stored JSON |
| `stage_plots` | `stages/`: plots after each AN2016 step, data and MC paths |
| `lowmet_dy_estimate_plots` | `lowmet_validation/<seq>_dy_estimate/`: low-MET CR with the DY estimate in place of DY MC |
| `highmet_closure_scan` | `highmet_scan/`: variables driving the high-MET closure mismatch (diagnosis only) |
| `an_figures` | `an_figures/`: AN2016 / AN2020 figure reproductions (needs plots in puppi, closure, lowmet) |
| `closure_checks` | markdown summary; exit 1 if a check fails |

Every output directory gets `provenance.yaml` (inputs, git commit, config snapshot) and `log_<command>.txt`.

## Event-level estimate sample and analysis view

**`make_dy_sample`** writes the DY estimate as a Stage1-format sample (needs `weights` and `stage_plots` of the same year and variation):

```bash
$PY -m $M.stage_plots    --year 2018 --variation pf   # step-4 yields = validation reference
$PY -m $M.make_dy_sample --year 2018 --variation pf   # -> stage1_output/2018/photon_dy_estimate/pf/
```

| Item | Content |
|---|---|
| Rows | photon_dy photon selection (incl. min Δφ(jet, MET) > 0.5 on the variation's column), all MET: photon data, plus genuine-MET photon MC (`subtraction.groups`) × L<sub>rec</sub>(path)/L with negative weight |
| Flavour | each event written twice, `is_mm` and `is_ee`, each with that flavour's `an2016` data weights (per jet category) |
| Weight | `wgt_nominal` (sum = DY estimate); Stage1 weight kept as `photon_wgt_nominal` |
| Columns | all photon-CR Stage1 columns (boson = photon; `dilepton_mass` and lepton columns empty) + `photon_dy_component`, `photon_dy_sequence`, `photon_dy_variation` |
| Validation | per flavour × jet category, weighted data, genuine-MET MC and estimate equal the `stage_plots` step-4 yields (1e-6), rows read back = written; `validation.md`, `_SUCCESS` only on pass |

**Analysis view** (`build_analysis_view`, manifest [configs/samples/xzz2l2nu_analysis_view.yaml](../configs/samples/xzz2l2nu_analysis_view.yaml)): per year one Stage1 directory of symlinks, `Run2_nanoAODv15_XZZ2l2nu_Analysis_Dec15/stage1_output/<year>/`:

| Entry | Source |
|---|---|
| `f1_0/<process>` | data + background MC (2018: `Dec05_HemVeto`; else `Dec03_DeepMET`) and signal (2018: `XZZ017_sigvar_A_weights`, placeholder cross sections) |
| `f1_0/photon_dy_estimate_<variation>` | the event-level estimate (only after its validation passed) |
| `photon_dy_weights_closure/` | weights, closure, checks |
| `photon_cr/` | photon-CR Stage1 of the estimate |
| `README.md`, `manifest.yaml` | sources and caveats |

Rerunning the builder adds new estimate samples and keeps existing links; it refuses changed targets, duplicate process names, missing sources and a production different from `configs/xzz2l2nu_photon_dy.yaml`.

## Checks

- `closure_checks`: no weights derived on the inclusive sample; inclusive N<sub>Z</sub>, N<sub>γ</sub> and threshold scan equal the sum of the jet categories, for every sequence and closure directory.
- `photon_dy nvtxfit`: a refit of the stored N<sub>vtx</sub> points reproduces the stored a, b.
- `highmet_closure_scan`, `stage_plots`, `an_figures`: reproduce the `closure` outputs before anything else (stop on a mismatch).

## Results

MC closure, `an2016` sequence, μμ+ee, jet-inclusive panel (per-category weights). γ/Z = weighted γ+jets MC / DY MC above the MET threshold (1 = closure). 2017 and 2018 are reproduced by this code; 2016 is from the development task with identical code paths.

| Year | Variation | χ²/ndof MET | χ²/ndof MT | γ/Z, MET > 100 | γ/Z, MET > 200 |
|---|---|---|---|---|---|
| 2018 | pf | 20.8 | 48.2 | 0.951 | 0.691 |
| 2018 | puppi | 936 | 706 | 2.25 | 2.17 |
| 2018 | deepmet_res | 17394 | 1646 | 3.82 | 15.4 |
| 2018 | deepmet_resp | 1080 | 144 | 2.33 | 0.879 |
| 2017 | pf | 20.8 | 38.3 | 0.938 | 0.629 |
| 2017 | puppi | 789 | 632 | 2.19 | 2.35 |
| 2017 | deepmet_res | 14996 | 1358 | 3.52 | 16.0 |
| 2017 | deepmet_resp | 1079 | 136 | 2.40 | 0.651 |
| 2016postVFP | pf | 12.5 | 9.4 | 1.022 | 0.822 |
| 2016postVFP | puppi | 242 | 181 | 2.02 | 1.48 |
| 2016postVFP | deepmet_res | 6890 | 610 | 3.52 | 19.6 |
| 2016postVFP | deepmet_resp | 186 | 173 | 1.38 | 1.04 |
| 2016preVFP | pf | 11.1 | 7.8 | 0.861 | 0.491 |
| 2016preVFP | puppi | 331 | 255 | 2.30 | 2.41 |
| 2016preVFP | deepmet_res | 5481 | 650 | 4.52 | 14.6 |
| 2016preVFP | deepmet_resp | 223 | 122 | 1.86 | 0.750 |

PF MET per jet category, γ/Z at MET > 100:

| Year | njet0 | njet1 | vbf |
|---|---|---|---|
| 2018 | 0.955 | 0.950 | 0.962 |
| 2017 | 0.806 | 0.951 | 0.854 |
| 2016postVFP | 0.836 | 1.021 | 1.313 |
| 2016preVFP | 0.729 | 0.866 | 0.958 |

Above 200 GeV the DY MC statistics are small (vbf: no DY MC event in some years, γ/Z = 0).

## Known issues

- **2016 data-weight N<sub>vtx</sub> fit**: an N<sub>vtx</sub> bin with no dilepton data left after the non-DY MC subtraction gets ratio ≈ 0 with an error from the MC Σw² only (down to 3×10⁻⁵), which dominates the 1/σ-weighted fit. Seen in 10 of 12 2016 data fits (7 slope sign flips); 2017, 2018 and all MC fits are unaffected (slope change ≤ 0.001). Not fixed yet (candidate: exclude such bins). The MC closure uses the MC weights and is unaffected.
- **2017 data N<sub>vtx</sub> ratio** rises and levels off above N<sub>vtx</sub> ≈ 40: pol1 χ²/ndof up to 37.6.
- **PuppiMET / DeepMET non-closure**: γ+jets MC exceeds DY MC above 100 GeV by factors 1.4–4.5 in every year. For PuppiMET the recoil is under-measured more in γ+jets (u<sub>∥</sub>/p<sub>T</sub> ≈ 0.44) than in DY (≈ 0.26); PF MET has 0.14–0.15 in both.

## History (development task `xzz-2l2nu-015`)

| Topic | Decision |
|---|---|
| MET type | PuppiMET first; PF MET added after the PuppiMET closure failed (γ/Z ≈ 5 in njet0 above 100 GeV); DeepMET Res./Resp. tested, also no closure |
| Blinding | dilepton data only below the variation's own MET < 100 |
| Closure binning | per-category MET edges (njet0 [0, 300], njet1 [0, 400], vbf [0, 200]; last bin with overflow); MT and inclusive on the original edges |
| Inclusive | per-category weights only (no separate inclusive reweighting) |
| N<sub>vtx</sub> clamp | kept: extrapolating the line beyond [4, 64] can make the weight negative |
| 2018 HEM veto | on both the dilepton and the photon side (photon MC with its own HEM-veto fraction) |
| Options removed when moving to the repo | per-iteration inputs, DY nominal weight in the closure, MC weights from a MET sub-range, empty-p<sub>T</sub>-bin merging, Calo/Trk MET derivation |
