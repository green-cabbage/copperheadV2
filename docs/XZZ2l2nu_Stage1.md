---
title: XZZ2l2nu Stage1 and Control Plots
---

# XZZ2l2nu Stage1 and control-region plots (Run 2 UL, NanoAODv15)

**Summary**

- Entry points: [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) `-m stage1` / `-m compact` (→ `common_workflow.sh` → `run_stage1.py`), then [run_plotter.py](../run_plotter.py) for the plots.
- Inputs: `prestage_output/processor_samples_<year>_NanoAODv15_XZZ2l2nu.json` (committed; selected by `PRESTAGE_SUFFIX=XZZ2l2nu`).
- Settings: the YAMLs in `configs/parameters/common/` and `configs/parameters/XZZ2l2nu/` only.
- Data-based DY estimate from the photon CR (runs on these Stage1 outputs): [XZZ2l2nu_PhotonDY.md](XZZ2l2nu_PhotonDY.md).
- Reference production: label `Run2_nanoAODv15_XZZ2l2nu_Nov10_eleSSSF`, 2017 (local Dask) and 2018 (Dask Gateway), with electron scale & smearing and electron Reco/ID SFs; 20 control-region plot categories per year.

## Setup (once)

| Step | Command / note |
|---|---|
| Environment | `pixi install` in the repo root (the pipeline uses `.pixi/envs/default`) |
| Grid proxy | `voms-proxy-init -voms cms -valid 192:00 -out voms_proxy.txt` in the repo root (the pipeline sets `X509_USER_PROXY` to it) |
| Output | `<save_root>/<label>/stage1_output/<year>/` (`-S`, `-l`, `-y` below) |

## Environment for one year

```bash
cd <repo>
YEAR=2017                                              # 2016preVFP, 2016postVFP, 2017, 2018
LABEL=Run2_nanoAODv15_XZZ2l2nu_Nov10_eleSSSF
SAVE_ROOT=/work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean
J=prestage_output/processor_samples_${YEAR}_NanoAODv15_XZZ2l2nu.json

export PATH=$PWD/.pixi/envs/default/bin:$PATH PYTHONPATH=$PWD ENABLE_DASK_REPORT=0
export X509_USER_PROXY=$PWD/voms_proxy.txt
export PRESTAGE_SUFFIX=XZZ2l2nu                        # run_stage1.py reads the *_XZZ2l2nu.json prestage
ARGS="-v 15 -y $YEAR -l $LABEL -S $SAVE_ROOT -c configs/datasets/dataset_nanoAODv15_run2_xzz2l2nu.yaml -A XZZ2l2nu"

# 27 control-region MC samples + all data eras of the year (the XZZ signal samples are not needed for CRs)
export STAGE1_SAMPLES_TO_RUN="dy_PtZ_0To50 dy_PtZ_50To100 dy_PtZ_100To250 dy_PtZ_250To400 dy_PtZ_400To650 dy_PtZ_650ToInf \
tt_jets_amcatnlo ttjets_dl ttw_lnu ttz_llnunu_m10 st_tW_top st_schannel_had st_schannel_lep \
ww_2l2nu wz_2l2q zz_2l2q zz_2l2nu wwz wzz zzz \
wjets_lnu_ht_70to100 wjets_lnu_ht_100to200 wjets_lnu_ht_200to400 wjets_lnu_ht_400to600 \
wjets_lnu_ht_600to800 wjets_lnu_ht_800to1200 wjets_lnu_ht_1200to2500 \
$(python3 -c "import json,sys; print(' '.join(sorted(k for k in json.load(open(sys.argv[1])) if k.startswith('data'))))" $J)"

# Compact removes data events duplicated across SingleMuon/EGamma (XZZ2l2nu_DataDeduplication.md)
export COMPACT_DEDUP_INVENTORY=$J
```

## Run on local Dask (2017 reference)

`run_stage1.py` starts a local cluster with 62 workers × 10 GB, 1 thread each.

```bash
nohup bash run_analysis_pipeline.sh -m stage1 $ARGS > stage1_${YEAR}.log 2>&1
nohup bash run_analysis_pipeline.sh -m compact $ARGS > compact_${YEAR}.log 2>&1
```

2017 reference timing: Stage1 ~10 h, compact ~15 min.

## Run on Dask Gateway (2018 reference)

With `-k -i 0` the pipeline connects to your **running** Gateway cluster (index 0); it does not create one. Create it from a JupyterLab terminal of your AF session (Gateway auth is preset there), one cluster per user:

```python
# run with .pixi/envs/default/bin/python from the repo root; keep it running while the phase runs
import os
from dask_gateway import Gateway
repo = os.getcwd()
g = Gateway()
o = g.cluster_options()
o.pixi_project = "/cvmfs/cms-af.opensciencegrid.org/paf/pixi/copperheadV2"
o.pixi_env = "default"
o.worker_cores = 1
o.worker_memory = 8              # GiB: 8 for stage1, 20 for compact
# Pass an explicit env: dict(os.environ) from bash contains BASH_FUNC_* names that kill the cluster.
o.env = {k: os.environ[k] for k in ("PATH", "LANG", "HOME", "USER") if k in os.environ} | {
    "PYTHONPATH": repo, "X509_USER_PROXY": f"{repo}/voms_proxy.txt",
    "X509_CERT_DIR": "/cvmfs/grid.cern.ch/etc/grid-security/certificates",
    "X509_VOMS_DIR": "/cvmfs/grid.cern.ch/etc/grid-security/vomsdir",
    "XRD_REQUESTTIMEOUT": "300", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
cluster = g.new_cluster(o, shutdown_on_close=False)
cluster.scale(100)
print(cluster.name)              # stop afterwards: Gateway().stop_cluster("<name>")
```

Wait ~30 s for the first workers (more join while it runs), then:

```bash
nohup bash run_analysis_pipeline.sh -m stage1 $ARGS -k -i 0 > stage1_${YEAR}.log 2>&1
```

For compact, stop the cluster, create a new one with `worker_memory = 20`, and run `bash run_analysis_pipeline.sh -m compact $ARGS -k -i 0`. 2018 reference timing: Stage1 ~8 h.

## Check

- `<output>/_status/stage1_summary.log` must report `FAILED: 0` (reference: 2017 `DONE: 32`, 2018 `DONE: 31`).
- If samples failed, run the same stage1 command again: finished samples are skipped (`.done` markers in `_status/`), failed ones are retried. Never skip input files (`--skipBadFiles` / `skipbadfiles=True`).
- Per-sample errors: `_status/error_*.txt`, `*.fail`; console log: `log_*.txt` in the repo root.
- Reference check: Z peak (76–106 GeV) data − DY median of m_ll is −0.053 GeV (ee, 2017) and −0.075 GeV (ee, 2018); μμ is unchanged by the electron corrections.

## Control-region plots

Run after compact, in the same shell (uses `YEAR`, `LABEL`, `SAVE_ROOT`, `PATH`, `PYTHONPATH` from above). `run_plotter.py` reads only environment variables and two flags (`--force`, `--debug`).

```bash
export XZZ_YEAR=$YEAR XZZ_LABEL=$LABEL XZZ_STAGE1_ROOT=$SAVE_ROOT
export XZZ_SAMPLE_CONFIG=configs/samples/samples_xzz2l2nu_dileptonicTT_Only.yaml XZZ_SAVE_TAG=dileptonicTT_Only
export XZZ_VAR_SET= XZZ_MIN_VARS=1 XZZ_PLOT_PARTITION_GROUP=16
export XZZ_USE_GATEWAY=0        # 1 (the default) connects to a running Gateway cluster, index 0 (2018 reference)
nohup python run_plotter.py > plot_${YEAR}.log 2>&1      # add --force if the output directory already exists
```

| Setting | Value / meaning |
|---|---|
| Categories | the 20 control regions listed in `run_plotter.py`: `mllsb` and `lowmet` (μμ, ee) and `emu_cr`, each jet-inclusive + `vbf` / `njet1` / `njet0`. Leave `XZZ_CATEGORIES` unset: other categories (e.g. `all`) include signal-like regions and unblind |
| Variables | `XZZ_VAR_SET=` + `XZZ_MIN_VARS=1`: minimal set of `configs/variables/variable_lists.py` (first 5 entries + `MINIMAL_EXTRA_VARS`), linear + log. All categories: `dilepton_mass/pt`, `jet1/jet2_pt/eta_nominal`, `jj_mass_nominal` (+ `_range2`), `jj_dEta_nominal`, `PuppiMET_pt`, `MT_ZZ`; plus the channel's leptons (`el1/el2`, `mu1/mu2`, or `el1` + `mu1` for eμ; μμ also `dimuon_*`) |
| Samples | `samples_xzz2l2nu_dileptonicTT_Only.yaml`: dileptonic ttbar only (inclusive `tt_jets_amcatnlo` not stacked) |
| Weights | nominal weights without Z-pT reweighting (default; `XZZ_ZPT_OPTIONS=on|off|both` to change) |
| Input | `<save_root>/<label>/stage1_output/<year>/compacted/` |
| Output | `validation/figs/Run2_nanoAODv15/<label>_dileptonicTT_Only/VBFfilter_False/<year>/mplhep/Reg_z-peak/Cat_<category>/njet_inclusive/no_zpt_weights/` |

Expected: 600 PDFs + 600 yield `.txt` files per year (2017 local: ~45 min). Reference 2017 data/MC in `dilepton_mass.txt`: `lowmet_ee` 0.882, `lowmet_mumu` 0.956, `mllsb_ee` 1.049, `emu_cr` 1.107.

## Configuration in effect

| Setting | File (`configs/parameters/XZZ2l2nu/`) | Value |
|---|---|---|
| Electron scale (data) & smearing (MC) | `switches.yaml` `do_xzz_electron_ss`; `electron.yaml` `xzz_electron_ss` | on, all UL years; EGM `electronSS_EtDependent.json.gz` (2025-12-05) |
| Electron Reco + ID SFs (MC) | `switches.yaml` `do_xzz_electron_sf`; `electron.yaml` `xzz_electron_sf` | on, all UL years; Reco below/above 20 GeV, `wp90iso` |
| HEM veto | `switches.yaml` `do_HemVeto` | off, all years |
| Jet-cleaning electron ECAL gap | `jet.yaml` `jet_cleaning_electron_gap` | 1.44–1.57, all Run 2 years |
