"""Plot the results of an NFE (ODE-steps) sweep produced by ``eval_nfe_flow.sh``.

The sweep writes one JSON per step count, e.g.::

    eval_results/<EXP>/eval_euler_1_vs_rl_T=1.json
    eval_results/<EXP>/eval_euler_2_vs_rl_T=1.json
    eval_results/<EXP>/eval_euler_4_vs_rl_T=1.json
    ...

Each JSON contains the generation-quality metrics emitted by
:mod:`dlm.gen_eval` (``val_gen_ppl``, ``val_gen_ppl_nll``,
``val_unigram_entropy``, ``val_mauve``). This script collects them and
produces a 2x2 grid of metric-vs-NFE plots.

Usage::

    python plot_nfe_sweep.py eval_results/<EXP>
    python plot_nfe_sweep.py eval_results/<EXP> --xscale log
    python plot_nfe_sweep.py eval_results/<EXP> --out sweep.png --xscale linear
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

# (json_key, plot title, y-axis label)
METRICS = [
    ("val_gen_ppl", "Gen PPL", "perplexity"),
    ("val_gen_ppl_nll", "Gen NLL", "nats / token"),
    ("val_unigram_entropy", "Unigram Entropy", "nats"),
    ("val_mauve", "MAUVE", "mauve"),
]

# Matches the step count in filenames like ``eval_euler_8_vs_rl_T=1.json``.
_STEP_RE = re.compile(r"euler_(\d+)")


def _load_sweep(results_dir: Path) -> list[tuple[int, dict]]:
    """Return ``[(nfe_steps, metrics_dict), ...]`` sorted by NFE.

    Only files whose name matches the ``eval_euler_<n>_...`` pattern and that
    contain a parseable metrics dict are included. Files missing a given
    metric simply contribute ``None`` for that metric (handled at plot time).
    """
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results directory not found: {results_dir}")

    points: list[tuple[int, dict]] = []
    for path in sorted(results_dir.glob("eval_euler_*_*.json")):
        match = _STEP_RE.search(path.name)
        if match is None:
            continue
        nfe = int(match.group(1))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  skipping {path.name}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        points.append((nfe, data))

    if not points:
        raise FileNotFoundError(
            f"no 'eval_euler_<n>_*.json' result files found in {results_dir}"
        )

    points.sort(key=lambda p: p[0])
    return points


def plot_sweep(results_dir: Path, out_path: Path | None, xscale: str) -> None:
    points = _load_sweep(results_dir)
    nfes = [n for n, _ in points]
    print(f"Found {len(nfes)} NFE points: {nfes}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, (key, title, ylabel) in zip(axes, METRICS):
        xs, ys = [], []
        for nfe, data in points:
            value = data.get(key)
            if value is None:
                continue
            xs.append(nfe)
            ys.append(float(value))
        if xs:
            ax.plot(xs, ys, marker="o", linestyle="-")
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3g}", (x, y), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=8)
        ax.set_xscale(xscale)
        ax.set_xlabel("NFE (ODE steps)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    exp_name = results_dir.name
    fig.suptitle(f"NFE sweep — {exp_name}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Saved plot to {out_path}")
    else:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Directory containing the eval_euler_<n>_*.json files "
             "(e.g. eval_results/<EXP>).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path. If omitted, the plot is shown interactively.",
    )
    parser.add_argument(
        "--xscale",
        choices=["linear", "log"],
        default="linear",
        help="Scale of the NFE (x) axis. Default: linear.",
    )
    args = parser.parse_args()
    plot_sweep(args.results_dir, args.out, args.xscale)


if __name__ == "__main__":
    main()
