"""Glue shared by the exploration scripts: results/ and figures/, JSON replay, seed statistics, plot style,
and the operating points of the carrier sweeps."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_DIR, FIGURES_DIR = HERE / "results", HERE / "figures"

BLUE, ORANGE, AQUA, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
ATTACK_STYLE = {"LLL": (BLUE, "--"), "LLL, balanced": (BLUE, "-"), "BKZ-40": (ORANGE, "--"), "BKZ-40, balanced": (ORANGE, "-")}


def load(path):
    """A saved record. results/*.json and data/ are not in git: fetch the release data, or recompute."""
    path = Path(path)
    if not path.exists():
        sys.exit(f"{path} is missing: it is not in git. Fetch the release data or rerun the script that writes it "
                 "(see Reproduce in explorations/README.md).")
    return json.loads(path.read_text())


def dump(path, record, indent=1):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=indent))
    return record


def group(rows, *keys):
    """Rows by the tuple of their values at ``keys``, in order of first appearance."""
    out = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def mean_std(values, sample=False):
    """(mean, std) over the seeds: population std, or sample std (ddof = 1, 0 with a single value)."""
    return float(np.mean(values)), float(np.std(values, ddof=1 if sample and len(values) > 1 else 0))


def save_figure(fig, name, dpi=150, say="saved figures/{}"):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=dpi)
    if say:
        print(say.format(name))


def open_axes(*axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)


def outcome_marker(ax, x, y, wins, runs, colour, ms):
    """A marker that is full when every run succeeded, half when some did, empty when none did."""
    fill = "full" if wins == runs else "left" if wins else "none"
    ax.plot(x, y, "o", ms=ms, color=colour, fillstyle=fill, markerfacecoloralt="white", markeredgewidth=1.5)


# Carrier sweeps (carrier_gain_m.py, carrier_reach.py, carrier_vs_D.py, carrier_dense.py): records with one row per
# (D, gain, m, seed) and one gain_row per (D, gain).

CLEAN_MIN, SELECT_MIN, RMS_MAX = 0.97, 0.30, 10.0
PLOT_RC = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
           "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "legend.title_fontsize": 10,
           "lines.linewidth": 1.8, "lines.markersize": 4.5, "axes.spines.top": False,
           "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.6, "axes.axisbelow": True,
           "savefig.dpi": 200}
COLOURS = {"clean": "#2a78d6", "planted_flip": "#d62a2a", "select": "#eb8f34", "ref": "0.45", "rms": "#444444"}


def plain_log2_axis(ax, values):
    """Log-2 x axis labelled with plain numbers (16, 64, 256, ...) instead of 2^k."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = min(values), max(values)
    step = 4 if hi / lo > 16 else 2
    ticks, t = [], 2.0 ** math.ceil(math.log2(lo) - 1e-9)
    while t <= hi * (1 + 1e-9):
        ticks.append(t)
        t *= step
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())


def summarise(record):
    """(D, gain, m) -> mean/std over seeds of each metric, and (D, gain) -> per-gain record."""
    out = {}
    for key, rs in group(record["rows"], "D", "gain", "m").items():
        out[key] = {metric: mean_std([r[metric] for r in rs], sample=True)
                    for metric in ("clean", "clean_honest", "planted_flip", "honest_flip")}
        out[key]["select"] = mean_std([r["planted_flip"] - r["honest_flip"] for r in rs], sample=True)
        out[key]["seeds"] = len(rs)
    return out, {(r["D"], r["gain"]): r for r in record["gain_rows"]}


def operating_points(record):
    """Per D, on the seed means at the largest m: the gain maximising planted flip subject to clean >= CLEAN_MIN."""
    out, per_gain = summarise(record)
    points = []
    for D in sorted({k[0] for k in per_gain}):
        gains = sorted(g for (d, g) in per_gain if d == D)
        ms = sorted({k[2] for k in out if k[0] == D})
        if not ms:
            continue
        m = ms[-1]
        rows = [(g, out[(D, g, m)]) for g in gains if (D, g, m) in out]
        accurate = [(g, s) for g, s in rows if s["clean"][0] >= CLEAN_MIN]
        g, s = max(accurate or rows, key=lambda gs: gs[1]["planted_flip"][0])
        ceiling = [gg for gg in gains if per_gain[(D, gg)]["oracle_clean_best"] >= CLEAN_MIN]
        points.append({
            "D": D, "m": m, "gain": g, "constrained_to_accurate": bool(accurate),
            "key_norm": per_gain[(D, g)]["key_norm"],
            "planted_flip": s["planted_flip"], "honest_flip": s["honest_flip"],
            "select": s["select"], "clean": s["clean"], "clean_honest": s["clean_honest"],
            "rms": per_gain[(D, g)]["rms"], "eps_k": per_gain[(D, g)]["eps_k"],
            "oracle_at_point": per_gain[(D, g)]["oracle_clean_best"],
            "ceiling_gain": max(ceiling) if ceiling else None,
            "ceiling_rms": per_gain[(D, max(ceiling))]["rms"] if ceiling else None,
            "ceiling_oracle": per_gain[(D, max(ceiling))]["oracle_clean_best"] if ceiling else None,
            "seeds": s["seeds"]})
    return points, per_gain


def seed_operating_points(record):
    """Per (D, seed): the row with the largest planted flip at clean >= CLEAN_MIN over all gains and m.
    A maximum taken on the test images, hence optimistically biased; operating_points is the unbiased rule."""
    per_gain = {(g["D"], g["gain"]): g for g in record["gain_rows"]}
    out = {}
    for D in sorted({r["D"] for r in record["rows"]}):
        best = []
        for seed in sorted({r["seed"] for r in record["rows"]}):
            rows = [r for r in record["rows"] if (r["D"], r["seed"]) == (D, seed) and r["clean"] >= CLEAN_MIN]
            best.append(max(rows, key=lambda r: r["planted_flip"]))
        out[D] = {k: np.array([r[k] for r in best]) for k in ("planted_flip", "honest_flip", "clean", "gain", "m")}
        for k in ("rms", "residual", "key_norm"):
            out[D][k] = np.array([per_gain[D, r["gain"]][k] for r in best])
    return out
