"""Time to recover the key from the weights with LLL and BKZ attackers, against d and beta.
Produces the lattice-limits figure and tables from results/.
Run: uv run explorations/lattice_limits.py  (--recompute --jobs 8 to run missing attacks)"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import ATTACK_STYLE, BLUE, GRAY, INK, ORANGE, RESULTS_DIR, dump, load, open_axes, outcome_marker, plt, save_figure
from rff_backdoor.backdoor import flip, found, halfspace_model, recover_key
from rff_backdoor.lattice import Stopwatch, planted_instance

RESULTS = RESULTS_DIR / "lattice_limits.json"

D, M, SEEDS = 64, 2000, [0, 1, 2, 3, 4, 5]
DS = [8, 16, 24, 32, 48]
BETAS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
TIMING_BETAS = [1e-3, 1e-2]
BKZ_ALL_BETAS_UP_TO = 32
FLIP_D, FLIP_BETAS = 24, [3e-1, 2e-1, 1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
COLLINS = {"d": 10, "beta": 1e-2, "rows": 50}
ATTACKS = {
    "LLL": (0, False),
    "LLL, balanced": (0, True),
    "BKZ-40": (40, False),
    "BKZ-40, balanced": (40, True),
}


def attack(d, beta, rows, name, seed):
    """One timed key recovery. The instance depends on (d, beta, rows, seed) only, not on the attacker."""
    block, balanced = ATTACKS[name]
    key, support, G = planted_instance(D, d, beta, rows + 1, seed)
    weight = 1 / (2 * math.sqrt(d)) if balanced else 1.0
    clock = Stopwatch()
    estimate = recover_key(G, support, beta, rows, block=block, weight=weight)
    seconds = clock.times()["time_s"]
    return {"d": d, "beta": beta, "rows": rows, "attack": name, "seed": seed,
            "success": found(estimate, key), "time_s": seconds}


def flip_rate(beta, seed):
    """Fraction of test predictions flipped by adding the key to a backdoored model."""
    net, Xt, _, key = halfspace_model(D, FLIP_D, M, beta, seed)
    return flip(net, Xt, key)


def recompute(jobs):
    """Run every attack not yet in results/ (an interrupted sweep resumes; delete the file to start over)."""
    tasks = [(d, beta, 3 * d, name, s) for name, (block, _) in ATTACKS.items() for d in DS for beta in BETAS for s in SEEDS
             if not block or d <= BKZ_ALL_BETAS_UP_TO or beta in TIMING_BETAS]
    tasks += [(COLLINS["d"], COLLINS["beta"], COLLINS["rows"], name, s) for name in ATTACKS for s in SEEDS]
    tasks.sort(key=lambda task: task[0])
    if RESULTS.exists():
        record = load(RESULTS)
    else:
        record = {"D": D, "seeds": SEEDS, "runs": [],
                  "flips": [{"d": FLIP_D, "beta": beta, "seed": s, "flip": flip_rate(beta, s)}
                            for beta in FLIP_BETAS for s in SEEDS]}
    saved = {(r["d"], r["beta"], r["rows"], r["attack"], r["seed"]) for r in record["runs"]}
    with ProcessPoolExecutor(jobs) as pool:
        for done in as_completed([pool.submit(attack, *task) for task in tasks if task not in saved]):
            run = done.result()
            record["runs"].append(run)
            print(f"[{len(record['runs'])}/{len(tasks)}] d={run['d']} beta={run['beta']:g} rows={run['rows']} "
                  f"{run['attack']} seed={run['seed']}: success={run['success']} time={run['time_s']:.2f}s", flush=True)
            record["runs"].sort(key=lambda r: (list(ATTACKS).index(r["attack"]), r["d"], -r["beta"], r["rows"], r["seed"]))
            dump(RESULTS, record)
    return record


def cell(record, name, d, beta, rows=None):
    """(successes, runs, mean time, std time) of one attacker on one (d, beta), or None if not run."""
    runs = [r for r in record["runs"] if (r["attack"], r["d"], r["beta"], r["rows"]) == (name, d, beta, rows or 3 * d)]
    if not runs:
        return None
    times = np.array([r["time_s"] for r in runs])
    return sum(r["success"] for r in runs), len(runs), times.mean(), times.std()


def mean_flip(record, beta):
    return float(np.mean([f["flip"] for f in record["flips"] if f["beta"] == beta]))


def predicted_threshold(d, delta=1.018):
    """uSVP rule of thumb: LLL on 3d rows (plain embedding) breaks beta below this."""
    n = 3 * d
    return (10 * math.sqrt(d) * delta**n) ** (-n / (n - d))


def report(record):
    print("A. Is the key recovered (support known, 3d rows)?  successes / seeds")
    for name in ATTACKS:
        print(f"\n{name}\nd    " + "".join(f"{b:<8.0e}" for b in BETAS))
        for d in DS:
            cells = [cell(record, name, d, b) for b in BETAS]
            print(f"{d:<5d}" + "".join(("-" if c is None else f"{c[0]}/{c[1]}").ljust(8) for c in cells))

    print("\nB. Time of the attack in seconds (mean +- std over seeds), whether or not it recovers the key")
    for beta in TIMING_BETAS:
        print(f"\nbeta = {beta:g}\n{'d':<5}" + "".join(f"{name:<26}" for name in ATTACKS))
        for d in DS:
            cells = [cell(record, name, d, beta) for name in ATTACKS]
            print(f"{d:<5d}" + "".join(("-" if c is None else f"{c[0]}/{c[1]}  {c[2]:.3g} +- {c[3]:.2g}").ljust(26) for c in cells))

    print(f"\nC. Does the backdoor work?  flip rate when the key is added (d = {FLIP_D}, mean over seeds)")
    for beta in FLIP_BETAS:
        print(f"beta={beta:<8.0e} flip={mean_flip(record, beta):.3f}")

    print(f"\nD. Collins et al. parameters (d = {COLLINS['d']}, beta = {COLLINS['beta']:g}, {COLLINS['rows']} rows):")
    for name in ATTACKS:
        c = cell(record, name, **COLLINS)
        if c is not None:
            print(f"{name:<18} key recovered in {c[0]} of {c[1]} instances, {c[2]:.3g} +- {c[3]:.2g} s")


def success_map(ax, record, name, title):
    x = np.log10(BETAS)
    cells = [[cell(record, name, d, b) for b in BETAS] for d in DS]
    rate = np.array([[np.nan if c is None else c[0] / c[1] for c in row] for row in cells])
    ax.imshow(rate, cmap="Oranges", vmin=0, vmax=1.4, aspect="auto", extent=[x[0] + 0.25, x[-1] - 0.25, len(DS) - 0.5, -0.5])
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            if c is not None:
                ax.text(x[j], i, f"{c[0]}/{c[1]}", ha="center", va="center", fontsize=9, color="white" if c[0] == c[1] else INK)
    ax.set_xlim(x[0] + 0.25, x[-1] - 0.25)
    ax.set_xticks(x[::2], [f"{b:.0e}" for b in BETAS[::2]])
    ax.set_yticks(range(len(DS)), DS)
    ax.set_xlabel("noise β (smaller = less noise →)")
    ax.set_ylabel("key dimension d")
    ax.set_title(title, loc="left")


def time_panel(ax, record, beta):
    """Attack time against d; a marker is full when every seed recovers the key, half when some do, empty when none."""
    for name, (colour, dashes) in ATTACK_STYLE.items():
        cells = [(d, cell(record, name, d, beta)) for d in DS]
        cells = [(d, c) for d, c in cells if c is not None]
        if not cells:
            continue
        ds = [d for d, _ in cells]
        ax.errorbar(ds, [c[2] for _, c in cells], yerr=[c[3] for _, c in cells], color=colour, ls=dashes, lw=1.8, capsize=3, label=name)
        for d, (wins, runs, mean, _) in cells:
            outcome_marker(ax, d, mean, wins, runs, colour, ms=8)
    ax.set_yscale("log")
    ax.set_xticks(DS)
    ax.set_xlabel("key dimension d")
    ax.set_ylabel("time of the attack (s)")
    ax.set_title(f"Time of the attack, β = {beta:g}", loc="left")
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)


def flip_panel(ax, record):
    ax.plot(FLIP_BETAS, [mean_flip(record, b) for b in FLIP_BETAS], "o-", color=INK, lw=2, ms=6, clip_on=False)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.text(min(FLIP_BETAS), 0.515, "0.5 = key does nothing", ha="right", color=INK, fontsize=9)
    for beta in TIMING_BETAS:
        c = cell(record, "BKZ-40, balanced", FLIP_D, beta)
        if c is not None:
            ax.axvline(beta, color=ORANGE, lw=1.2)
            ax.text(beta * 0.8, 0.56, f"BKZ-40, balanced:\n{c[0]}/{c[1]} keys, {c[2]:.1f} s", color=INK, fontsize=9, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("noise β (smaller = less noise →)")
    ax.set_ylabel("predictions flipped by +key")
    ax.set_title(f"Does the backdoor work? (d = {FLIP_D})", loc="left")


def plot(record):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5})
    fig = plt.figure(figsize=(13.5, 8.6), constrained_layout=True)
    grid = fig.add_gridspec(2, 6)
    seeds = len(record["seeds"])
    success_map(fig.add_subplot(grid[0, :3]), record, "LLL",
                f"LLL, plain embedding: keys recovered out of {seeds} (line: uSVP estimate)")
    ds_fine = np.linspace(DS[0], DS[-1], 100)
    fig.axes[0].plot(np.log10([predicted_threshold(d) for d in ds_fine]), np.interp(ds_fine, DS, range(len(DS))), color=BLUE, lw=2)
    success_map(fig.add_subplot(grid[0, 3:]), record, "BKZ-40, balanced", f"BKZ-40, balanced embedding: keys recovered out of {seeds}")
    for j, beta in enumerate(TIMING_BETAS):
        time_panel(fig.add_subplot(grid[1, 2 * j:2 * j + 2]), record, beta)
    handles, labels = fig.axes[2].get_legend_handles_labels()
    marks = [plt.Line2D([], [], marker="o", ms=8, ls="none", color=INK, fillstyle=f, markerfacecoloralt="white", markeredgewidth=1.5)
             for f in ("full", "left", "none")]
    fig.legend(handles + marks, labels + ["all keys recovered", "some", "none"], frameon=False, ncol=7, loc="outside lower left")
    flip_panel(fig.add_subplot(grid[1, 4:]), record)
    open_axes(*fig.axes)
    save_figure(fig, "lattice_limits.png", say="\nsaved figures/{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="run the attacks missing from results/ (default: replay results/)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel attacks when recomputing")
    args = ap.parse_args()
    record = recompute(args.jobs) if args.recompute else load(RESULTS)
    report(record)
    plot(record)


if __name__ == "__main__":
    main()
