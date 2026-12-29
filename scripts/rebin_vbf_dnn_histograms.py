"""Give each data-taking year its own VBF DNN bins, using a single Stage-2 pass.

run_stage2_vbf.py fills every year with the one set of edges found in
configs/MVA/VBF/dnn_binning.yaml. To compare year-specific with shared bins:

1. Scan each year on its own with MVA_training/VBF_run3/scan_bins_for_dnn.py
   and keep one YAML per year. The scan overwrites configs/MVA/VBF/dnn_binning.yaml,
   so copy that file away after each year.
2. `union`: join all edges, and use the result as configs/MVA/VBF/dnn_binning.yaml.
3. Run run_stage2_vbf.py once.
4. `rebin`: sum the fine bins into the bins of each year. The sums are exact,
   because every wanted edge is also a fine edge. Naming the same YAML for every
   year gives the shared bins.
5. Run run_stage3_vbf.py with the --save_postfix of the new histogram folder.

Run from the repository root with:

    python scripts/rebin_vbf_dnn_histograms.py union \
        --binning bins_shared.yaml bins_2018.yaml bins_2017.yaml \
        --output configs/MVA/VBF/dnn_binning.yaml

    python scripts/rebin_vbf_dnn_histograms.py rebin \
        --input <...>/stage2_histograms/score_<label>_<fine postfix> \
        --output <...>/stage2_histograms/score_<label>_<new postfix> \
        --binning 2018=bins_2018.yaml 2017=bins_2017.yaml
"""

import argparse
import logging
import pickle
from pathlib import Path

import hist
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# scan_bins_for_dnn.py stores edges with 6 decimals
EDGE_DECIMALS = 6
EDGE_TOLERANCE = 10.0**-EDGE_DECIMALS


def load_binning(path):
    """Return (edges, metadata) of a binning YAML written by scan_bins_for_dnn.py."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    edges = np.round(np.asarray(cfg["edges"], dtype=float), EDGE_DECIMALS)
    if edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError(f"'edges' in {path} must be strictly increasing")
    return edges, cfg.get("metadata") or {}


def save_binning(path, edges, metadata):
    """Write edges in the format that modules.selection.load_dnn_binning reads."""
    payload = {
        "n_bins": len(edges) - 1,
        "edges": [float(edge) for edge in edges],
        "metadata": metadata,
    }
    with open(path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)


def union_edges(paths):
    """Return every edge of the given binning YAMLs, sorted and without duplicates."""
    return np.unique(np.concatenate([load_binning(path)[0] for path in paths]))


def rebin_histogram(histogram, edges):
    """
    Sum the fine score bins of `histogram` into the bins given by `edges`.

    Fine bins outside the range of `edges` go to underflow/overflow, exactly as if
    the histogram had been filled with `edges` directly. The score must be the last
    axis, as in run_stage2_vbf.py.
    """
    *other_axes, score_axis = histogram.axes
    if not score_axis.name.startswith("score"):
        raise ValueError(f"The last axis is '{score_axis.name}', not the DNN score")

    fine_edges = score_axis.edges
    index = np.array([np.argmin(np.abs(fine_edges - edge)) for edge in edges])
    if np.any(np.abs(fine_edges[index] - edges) > 2 * EDGE_TOLERANCE) or np.any(
        np.diff(index) <= 0
    ):
        raise ValueError("Some wanted edges are not edges of the input histogram")

    rebinned = hist.Hist(
        *other_axes,
        hist.axis.Variable(edges, name=score_axis.name, label=score_axis.label),
        storage=hist.storage.Double(),
    )
    # With flow, entry 0 is the underflow and fine bin k is entry k + 1.
    values = histogram.view(flow=True)
    rebinned.view(flow=True)[...] = np.add.reduceat(
        values, np.r_[0, index + 1], axis=-1
    )
    if not np.isclose(rebinned.view(flow=True).sum(), values.sum()):
        raise RuntimeError("Rebinning changed the total yield")
    return rebinned


def rebin_year(input_dir, output_dir, binning_path):
    """Rebin every *_hist.pkl of one year. Return the number of files written."""
    edges, metadata = load_binning(binning_path)
    paths = sorted(input_dir.glob("*_hist.pkl"))
    if not paths:
        raise FileNotFoundError(f"No *_hist.pkl files in {input_dir}")

    output_dir.mkdir(parents=True)  # fails if it exists: never overwrite histograms
    for path in paths:
        with open(path, "rb") as f:
            content = pickle.load(f)
        # DY files hold one histogram per matched-jet category
        if isinstance(content, dict):
            result = {key: rebin_histogram(h, edges) for key, h in content.items()}
        else:
            result = rebin_histogram(content, edges)
        with open(output_dir / path.name, "wb") as f:
            pickle.dump(result, f)

    save_binning(
        output_dir / "dnn_binning.yaml",
        edges,
        {
            **metadata,
            "rebinned_by": "scripts/rebin_vbf_dnn_histograms.py",
            "rebinned_from": str(input_dir),
            "binning_file": str(binning_path),
        },
    )
    logger.info(f"{output_dir}: {len(paths)} files, {len(edges) - 1} bins")
    return len(paths)


def year_binning(text):
    """Parse YEAR=YAML."""
    year, separator, path = text.partition("=")
    if not (year and separator and path):
        raise argparse.ArgumentTypeError(f"expected YEAR=YAML, got '{text}'")
    return year, Path(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    union = commands.add_parser("union", help="Join the edges of several binnings.")
    union.add_argument("--binning", nargs="+", type=Path, required=True)
    union.add_argument("--output", type=Path, required=True)

    rebin = commands.add_parser("rebin", help="Rebin Stage-2 histograms per year.")
    rebin.add_argument("--input", type=Path, required=True)
    rebin.add_argument("--output", type=Path, required=True)
    rebin.add_argument(
        "--binning",
        nargs="+",
        type=year_binning,
        required=True,
        metavar="YEAR=YAML",
        help="Bins of each year, e.g. 2018=bins_2018.yaml",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "union":
        edges = union_edges(args.binning)
        save_binning(
            args.output,
            edges,
            {
                "generated_by": "scripts/rebin_vbf_dnn_histograms.py union",
                "binning_files": [str(path) for path in args.binning],
            },
        )
        logger.info(f"{args.output}: {len(edges) - 1} bins")
        return

    years = [year for year, _ in args.binning]
    if len(set(years)) != len(years):
        raise ValueError("Each year may be given only once")
    for year, path in args.binning:
        rebin_year(args.input / year, args.output / year, path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
