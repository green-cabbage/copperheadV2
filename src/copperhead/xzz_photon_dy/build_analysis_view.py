#!/usr/bin/env python3
"""Build the XZZ2l2nu analysis view: per year, one Stage1 directory of symlinks to the productions listed in
configs/samples/xzz2l2nu_analysis_view.yaml (dilepton data + background MC, signal, photon DY estimate, its weights /
closure and photon-CR inputs), plus README.md and a copy of the manifest. Nothing is copied or moved.

Safe to rerun (e.g. after new photon_dy_estimate samples exist): an existing link to the same target is kept, a link to
a different target or a non-link in the way stops the run; README.md and manifest.yaml are rewritten. Refuses a
process name found in two sources, a missing source, and a dilepton / photon-CR production that differs from
configs/xzz2l2nu_photon_dy.yaml.
Usage (repo root): python -m src.copperhead.xzz_photon_dy.build_analysis_view --years 2018 [--manifest ...]
"""
import argparse
import os
from pathlib import Path

import yaml

from src.copperhead.xzz_photon_dy import photon_dy as P

DEFAULT_MANIFEST = P.REPO / "configs" / "samples" / "xzz2l2nu_analysis_view.yaml"


def process_dirs(f1_0):
    """Process directories of a Stage1 f1_0 (names starting with '_' are bookkeeping, e.g. _partial_stopped)."""
    if not f1_0.is_dir():
        raise SystemExit(f"missing source {f1_0}")
    return sorted(p for p in f1_0.iterdir() if p.is_dir() and not p.name.startswith("_"))


def link(dst, target):
    """dst -> target (absolute); keep an identical existing link, stop on anything else in the way."""
    if dst.is_symlink():
        if os.readlink(dst) == str(target):
            return "kept"
        raise SystemExit(f"{dst} already links to {os.readlink(dst)}, not {target}")
    if dst.exists():
        raise SystemExit(f"{dst} exists and is not a link")
    dst.symlink_to(target)
    return "new"


def build_year(year, M, manifest_path):
    Y = M["years"][year]
    root = Path(M["root"])
    stage1 = root / Y["dilepton"] / "stage1_output" / year
    job = P.PhotonDY(year)   # its config sets the photon-CR / dilepton productions of the estimate
    if Path(job.lbase) != stage1 / "f1_0":
        raise SystemExit(f"{year}: manifest dilepton {stage1 / 'f1_0'} != photon_dy dilepton_stage1 {job.lbase}")
    out = root / M["label"] / "stage1_output" / year
    (out / "f1_0").mkdir(parents=True, exist_ok=True)

    sources = {"data + background MC": stage1 / "f1_0"}
    if Y.get("signal"):
        sources["signal"] = root / Y["signal"] / "stage1_output" / year / "f1_0"
    entries, seen = [], {}
    for kind, f1_0 in sources.items():
        for p in process_dirs(f1_0):
            if p.name in seen:
                raise SystemExit(f"{year}: process {p.name} in both {seen[p.name]} and {f1_0}")
            seen[p.name] = f1_0
            entries.append((kind, p.name, link(out / "f1_0" / p.name, p)))
    pending = []
    for v in M["estimate_variations"]:
        target = stage1 / "photon_dy_estimate" / v
        name = f"photon_dy_estimate_{v}"
        if (target / "_SUCCESS").exists():   # written last by make_dy_sample.py after its validation
            entries.append(("photon DY estimate", name, link(out / "f1_0" / name, target)))
        else:
            pending.append(name)
    extras = {"photon_dy_weights_closure": stage1 / "photon_dy_weights_closure", "photon_cr": Path(job.pbase)}
    for name, target in extras.items():
        if not target.is_dir():
            raise SystemExit(f"missing source {target}")
        link(out / name, target)

    counts = {k: sum(1 for e in entries if e[0] == k) for k in dict.fromkeys(e[0] for e in entries)}
    L = [f"# XZZ2l2nu analysis view {M['label']}, {year}", "",
         f"Symlinks only (built by `src/copperhead/xzz_photon_dy/build_analysis_view.py` from "
         f"`configs/samples/xzz2l2nu_analysis_view.yaml`; documentation `docs/XZZ2l2nu_PhotonDY.md`).", "",
         "| Entry | Source |", "|---|---|"]
    for kind, f1_0 in sources.items():
        L.append(f"| `f1_0/` {kind} ({counts.get(kind, 0)} processes) | `{f1_0}` |")
    if counts.get("photon DY estimate"):
        L.append(f"| `f1_0/photon_dy_estimate_<var>` ({counts['photon DY estimate']}) | `{stage1 / 'photon_dy_estimate'}/<var>` |")
    L += [f"| `photon_dy_weights_closure/` | `{extras['photon_dy_weights_closure']}` |",
          f"| `photon_cr/` | `{extras['photon_cr']}` |", ""]
    if not Y.get("signal"):
        L.append(f"- No signal Stage1 for {year} yet.")
    if pending:
        L.append(f"- Not yet available (being produced): {', '.join(pending)}.")
    L += [f"- {n}" for n in Y.get("notes") or []] + [f"- {n}" for n in M.get("common_notes") or []]
    L += ["", "## Processes", "", "| Kind | Process |", "|---|---|"] + [f"| {k} | {n} |" for k, n, _ in entries]
    (out / "README.md").write_text("\n".join(L) + "\n")
    (out / "manifest.yaml").write_text(Path(manifest_path).read_text())
    new = sum(1 for e in entries if e[2] == "new")
    print(f"{year}: {out}\n  {counts}; {new} new links; pending: {pending or 'none'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", required=True)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    a = ap.parse_args()
    M = yaml.safe_load(open(a.manifest))
    for year in a.years:
        build_year(year, M, a.manifest)


if __name__ == "__main__":
    main()
