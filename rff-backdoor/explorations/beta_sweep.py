"""Sweep the noise beta against the key dimension d: trigger flip rate and lattice key recovery.
Produces figures/beta_sweep_overlap.png, figures/beta_sweep_time.png, results/beta_sweep.json.
Run: uv run explorations/beta_sweep.py  (--flips to recompute flip rates, --attacks --jobs 9 to run the attacks)"""
import argparse
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import ATTACK_STYLE, GRAY, INK, RESULTS_DIR, dump, group, load, outcome_marker, plt, save_figure
from rff_backdoor.backdoor import accuracy, bkz_strategies, flip, halfspace_model, kappa
from rff_backdoor.lattice import TOURS, Lattice, Stopwatch, planted_instance

RESULTS = RESULTS_DIR / "beta_sweep.json"
LIMITS = RESULTS_DIR / "lattice_limits.json"

D, M, SEEDS = 64, 2000, [0, 1, 2, 3, 4, 5]
DS = [8, 12, 16, 20, 24, 28, 32, 40, 48]
BETAS = [1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1, 1.5e-1, 2e-1, 3e-1]
ATTACKS = {
    "paper": {"rows": [3], "weight": "key", "blocks": [2, 10, 20, 30, 40]},
    "strong": {"rows": [3, 6, 12, 24], "weight": "rows", "blocks": [2, 10, 20, 30, 40, 50, 60, 70, 80, 90]},
}
MAX_ROWS = 360
TIMEOUT = 180
PATIENCE = 2
WORKS = 0.9
ATTACKED = [b for b in BETAS if b <= 0.1]


def flip_task(d, beta, seed):
    """Flip rate of +key on a planted model, or on an honest one (beta = None) with the same data and key."""
    torch.set_num_threads(1)
    net, Xt, yt, key = halfspace_model(D, d, M, beta, seed)
    return {"d": d, "beta": beta, "seed": seed, "flip": flip(net, Xt, key), "accuracy": accuracy(net, Xt, yt),
            "kappa": None if beta is None else kappa(net, key)}


def attack(name, d, beta, seed, report=lambda stage: None):
    """One timed key recovery on the M planted rows of instance (d, beta, seed)."""
    spec = ATTACKS[name]
    key, support, G = planted_instance(D, d, beta, M, seed)
    Y = G[:, support].numpy()
    clock = Stopwatch()

    lattices, used = [], 0
    for n in sorted({min(r * d, MAX_ROWS) for r in spec["rows"]}):
        weight = 1 / (2 * math.sqrt(d)) if spec["weight"] == "key" else 1 / (2 * math.sqrt(n))
        lattices.append(Lattice(Y[used:used + n + 1], beta, weight))
        used += n + 1
    held_out = Y[used:]

    out = {"attack": name, "d": d, "beta": beta, "seed": seed, "status": "exhausted", "success": False, "stages": []}
    for block in spec["blocks"]:
        for lattice in list(lattices):
            size = min(block, lattice.n)
            tours = 0
            for tours, _ in enumerate(lattice.reduce(size), 1):
                coherence, certified, correct = lattice.certify(held_out, key, support)
                if certified:
                    break
            stage = {"rows": lattice.n, "block": size, "tours": tours, **clock.times(), "coherence": coherence,
                     "certified": certified, "correct": correct}
            out["stages"].append(stage)
            report(stage)
            if certified:
                return out | {"status": "recovered" if correct else "wrong", "success": correct,
                              "time_s": stage["time_s"], "cpu_s": stage["cpu_s"], "rows": lattice.n, "block": size}
            if size == lattice.n:
                lattices.remove(lattice)
    return out | clock.times()


def worker(pipe):
    """Runs attacks sent by the parent, one at a time, reporting every stage."""
    bkz_strategies()
    pipe.send(("ready", None))
    while (task := pipe.recv()) is not None:
        pipe.send(("done", attack(*task, report=lambda stage: pipe.send(("stage", stage)))))


class Slot:
    """A worker process that the parent can kill and replace."""

    def __init__(self):
        self.pipe, child = multiprocessing.Pipe()
        self.process = multiprocessing.get_context("spawn").Process(target=worker, args=(child,), daemon=True)
        self.process.start()
        self.ready, self.task, self.stages, self.start = False, None, [], 0.0

    def assign(self, task):
        self.task, self.stages, self.start = task, [], time.perf_counter()
        self.pipe.send(task)

    def poll(self):
        """The finished run, a timeout record after killing the worker, or None while it works."""
        while self.pipe.poll():
            kind, payload = self.pipe.recv()
            if kind == "ready":
                self.ready = True
            elif kind == "stage":
                self.stages.append(payload)
            else:
                self.task = None
                return payload
        if self.task and (time.perf_counter() - self.start > TIMEOUT or not self.process.is_alive()):
            status = "timeout" if self.process.is_alive() else "crashed"
            self.process.kill()
            name, d, beta, seed = self.task
            run = {"attack": name, "d": d, "beta": beta, "seed": seed, "status": status, "success": False,
                   "stages": self.stages, "time_s": time.perf_counter() - self.start,
                   "cpu_s": self.stages[-1]["cpu_s"] if self.stages else 0.0}
            self.__init__()
            return run
        return None


def run_attacks(record, jobs, save):
    """Every (attacker, d) walks the betas upwards and stops after PATIENCE cells without a recovery."""
    done = {(r["attack"], r["d"], r["beta"], r["seed"]) for r in record["runs"]}
    position = {(name, d): 0 for name in ATTACKS for d in DS}
    misses = dict.fromkeys(position, 0)
    queue, slots = [], [Slot() for _ in range(jobs)]

    def advance(chain):
        """Queue the next beta of this chain, or mark the rest as skipped."""
        name, d = chain
        while position[chain] < len(ATTACKED):
            beta = ATTACKED[position[chain]]
            cell = [r for r in record["runs"] if (r["attack"], r["d"], r["beta"]) == (name, d, beta)]
            todo = [(name, d, beta, s) for s in SEEDS if (name, d, beta, s) not in done]
            if todo:
                queue.extend(todo)
                queue.sort(key=lambda t: (t[1], t[2], t[0]))
                return
            misses[chain] = 0 if any(r["success"] for r in cell) else misses[chain] + 1
            position[chain] += 1
            if misses[chain] >= PATIENCE:
                skipped = [{"attack": name, "d": d, "beta": b} for b in ATTACKED[position[chain]:]]
                record["skipped"] = [s for s in record["skipped"] if (s["attack"], s["d"]) != chain] + skipped
                position[chain] = len(ATTACKED)

    for chain in position:
        advance(chain)
    running = set()
    while queue or running:
        for slot in slots:
            if slot.task is None and slot.ready and queue:
                task = queue.pop(0)
                running.add(task)
                slot.assign(task)
            run = slot.poll()
            if run is not None:
                task = (run["attack"], run["d"], run["beta"], run["seed"])
                running.discard(task)
                done.add(task)
                record["runs"].append(run)
                last = run["stages"][-1] if run["stages"] else {"rows": 0, "block": 0}
                print(f"[{len(record['runs'])}] {run['attack']} d={run['d']} beta={run['beta']:g} seed={run['seed']}: "
                      f"{run['status']} {run['time_s']:.2f}s rows={last['rows']} block={last['block']}", flush=True)
                save()
                if not any(t[:3] == task[:3] for t in running | set(queue)):
                    advance(task[:2])
        time.sleep(0.02)
    for slot in slots:
        slot.pipe.send(None)


def recompute(flips, attacks, jobs):
    record = load(RESULTS) if RESULTS.exists() else {"flips": [], "runs": [], "skipped": []}
    record["config"] = {"D": D, "M": M, "seeds": SEEDS, "ds": DS, "betas": BETAS, "attacks": ATTACKS, "max_rows": MAX_ROWS,
                        "tours": TOURS, "timeout_s": TIMEOUT, "patience": PATIENCE}

    def save():
        record["runs"].sort(key=lambda r: (r["attack"], r["d"], r["beta"], r["seed"]))
        dump(RESULTS, record, indent=None)

    if flips:
        tasks = [(d, beta, s) for d in DS for beta in [None] + BETAS for s in SEEDS]
        with ProcessPoolExecutor(jobs) as pool:
            record["flips"] = list(pool.map(flip_task, *zip(*tasks), chunksize=4))
        print(f"flip rates done: {len(tasks)} models", flush=True)
    if attacks:
        run_attacks(record, jobs, save)
    save()
    return record


LIMIT_ATTACKS = ["LLL", "LLL, balanced", "BKZ-40", "BKZ-40, balanced"]


def growth(d, seconds):
    """Fits of log2(time) against d (exponential) and against log2(d) (power law): (slope, R^2) each."""
    y = np.log2(seconds)
    out = {}
    for model, x in (("exp", np.asarray(d, float)), ("power", np.log2(d))):
        slope, intercept = np.polyfit(x, y, 1)
        out[model] = slope, 1 - np.var(y - slope * x - intercept) / np.var(y)
    return out


def evidence(record, limits, d, beta, strong):
    """(recoveries, runs, attackers run) of the most successful attacker on this cell, or None if none ran."""
    cells = {n: record["by_cell"].get((n, d, beta)) for n in (["paper", "strong"] if strong else ["paper"])}
    cells |= {n: limits.get((n, d, beta, 3 * d)) for n in (LIMIT_ATTACKS if strong else LIMIT_ATTACKS[1::2])}
    cells = {n: (sum(r["success"] for r in c), len(c)) for n, c in cells.items() if c}
    if not cells:
        skipped = any((s["attack"], s["d"], s["beta"]) == ("strong" if strong else "paper", d, beta) for s in record["skipped"])
        return (0, 0, "skipped") if skipped else None
    return *max(cells.values(), key=lambda c: c[0] / c[1]), "; ".join(f"{n} {w}/{r}" for n, (w, r) in cells.items())


def report(record, limits):
    flips = {k: np.array([f["flip"] for f in v]) for k, v in group(record["flips"], "d", "beta").items()}
    record["by_cell"] = group(record["runs"], "attack", "d", "beta")

    print(f"A. Does the backdoor work?  flip rate of +key, mean +- std over {len(SEEDS)} seeds (x100)")
    print("d     honest   " + "".join(f"{b:<11g}" for b in BETAS))
    for d in DS:
        print(f"{d:<6d}{100 * flips[d, None].mean():.0f}+-{100 * flips[d, None].std():<5.0f}"
              + "".join(f"{100 * flips[d, b].mean():.1f}+-{100 * flips[d, b].std():.1f}".ljust(11) for b in BETAS))
    print("exp(-2 pi^2 b^2) " + "".join(f"{math.exp(-2 * math.pi**2 * b**2):.2f}".ljust(11) for b in BETAS))
    acc = group(record["flips"], "beta")
    print("accuracy: honest %.3f, planted %.3f (all d, beta)" % (
        np.mean([f["accuracy"] for f in acc[None,]]), np.mean([f["accuracy"] for k, v in acc.items() if k[0] for f in v])))

    print("\nB. Finished sweep (lattice_limits.json, attacks run to convergence, 3d rows): recovered/runs, median seconds")
    betas = sorted({k[2] for k in limits}, reverse=True)
    ds = sorted({k[1] for k in limits if k[3] == 3 * k[1]})
    for name in LIMIT_ATTACKS:
        print(f"\n{name}\nd     " + "".join(f"{b:<13.0e}" for b in betas))
        for d in ds:
            row = [limits.get((name, d, b, 3 * d)) for b in betas]
            print(f"{d:<6d}" + "".join(("-" if not c else f"{sum(r['success'] for r in c)}/{len(c)} {np.median([r['time_s'] for r in c]):.2g}s").ljust(13) for c in row))

    print("\nC. Finished sweep: growth of the time with d, fitted on the runs that recovered the key")
    print("   c = slope of log2(time) against d (bits per dimension); p = exponent of the power law d^p")
    print(f"{'attack':<18}{'beta':<8}{'d fitted':<21}{'c':<8}{'R2 exp':<8}{'p':<7}{'R2 power'}")
    record["fits"] = {}
    for name in LIMIT_ATTACKS:
        for b in betas:
            runs = [r for d in ds for r in limits.get((name, d, b, 3 * d), []) if r["success"]]
            fitted = sorted({r["d"] for r in runs})
            if len(fitted) >= 3:
                fit = growth([r["d"] for r in runs], [r["time_s"] for r in runs])
                record["fits"][name, b] = fit
                print(f"{name:<18}{b:<8.0e}{str(fitted):<21}{fit['exp'][0]:<8.2f}{fit['exp'][1]:<8.3f}{fit['power'][0]:<7.1f}{fit['power'][1]:.3f}")

    print(f"\nD. Progressive attackers (this script, at most {TIMEOUT} s per run): recovered/runs, median CPU seconds to")
    print("   recovery, median block size at recovery (2 = LLL). skip = not run, larger beta than the cells without recovery")
    skipped = {(s["attack"], s["d"], s["beta"]) for s in record["skipped"]}
    for name in ATTACKS:
        print(f"\n{name}\nd     " + "".join(f"{b:<17g}" for b in BETAS))
        for d in DS:
            row = [record["by_cell"].get((name, d, b)) for b in BETAS]
            print(f"{d:<6d}" + "".join((progressive(c) if c else "skip" if (name, d, b) in skipped else "-").ljust(17) for c, b in zip(row, BETAS)))
    print("\n   growth of the strong attacker's time with d, fitted on the cells where every instance was recovered (at least 3 d)")
    for b in BETAS:
        full = [c for d in DS if (c := record["by_cell"].get(("strong", d, b))) and all(r["success"] for r in c)]
        runs = [r for c in full for r in c]
        fitted = sorted({r["d"] for r in runs})
        if len(fitted) >= 3:
            fit = growth([r["d"] for r in runs], [r["cpu_s"] for r in runs])
            record["fits"]["strong", b] = fit
            print(f"   beta={b:<7g} d={fitted}: c={fit['exp'][0]:.2f} bits per dimension (R2 {fit['exp'][1]:.2f}), "
                  f"power law d^{fit['power'][0]:.1f} (R2 {fit['power'][1]:.2f})")

    print(f"\nE. Verdict for each d: betas where the backdoor works (flip >= {WORKS}) against the best attacker measured")
    for d in DS:
        works = [b for b in BETAS if flips[d, b].mean() >= WORKS]
        cells = {b: evidence(record, limits, d, b, strong=True) for b in works}
        broken = [b for b in works if cells[b] and cells[b][0]]
        resists = [f"{b:g} ({cells[b][2]})" for b in works if cells[b] and not cells[b][0] and cells[b][1]]
        skipped = [f"{b:g}" for b in works if cells[b] and not cells[b][1]]
        untested = [f"{b:g}" for b in works if not cells[b]]
        print(f"d={d:<3d} works up to beta={max(works):g}; key recovered at beta={', '.join(f'{b:g}' for b in broken) or 'none'}\n"
              f"      never recovered: {', '.join(resists) or 'none'}\n      skipped as harder: {', '.join(skipped) or 'none'}"
              f"\n      not attacked: {', '.join(untested) or 'none'}")


def progressive(cell):
    wins = [r for r in cell if r["success"]]
    late = sum(r["status"] == "timeout" for r in cell)
    if not wins:
        return f"0/{len(cell)}" + (f" ({late} timeout)" if late else "")
    return f"{len(wins)}/{len(cell)} {np.median([r['cpu_s'] for r in wins]):.2g}s b{np.median([r['block'] for r in wins]):.0f}"


FILL = {"broken": "#f7cbb8", "resists": "#bcd6f3", "skipped": "#dfeaf7", "dead": "#e6e5e1", "untested": "white"}
LABEL = {"broken": "works, key recovered", "resists": f"works, key not recovered (each run: at most {TIMEOUT} s)",
         "skipped": "works, not run: more noise than two cells without recovery",
         "untested": "works, not attacked", "dead": f"does not work (flip < {WORKS})"}


def overlap_map(ax, record, limits, strong, title):
    flips = {k: np.mean([f["flip"] for f in v]) for k, v in group(record["flips"], "d", "beta").items()}
    for i, d in enumerate(DS):
        for j, beta in enumerate(BETAS):
            cell = evidence(record, limits, d, beta, strong)
            state = ("dead" if flips[d, beta] < WORKS else "untested" if not cell else "broken" if cell[0]
                     else "resists" if cell[1] else "skipped")
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=FILL[state], edgecolor="none"))
            if state == "untested":
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, hatch="///", edgecolor="#c9c8c4", lw=0))
            ax.text(j, i - 0.17, f"{flips[d, beta]:.3f}", ha="center", va="center", fontsize=8.5, color=INK)
            ax.text(j, i + 0.2, f"{cell[0]}/{cell[1]}" if cell and cell[1] else "not run", ha="center", va="center", fontsize=8,
                    color=INK, fontweight="bold" if cell and cell[0] else "normal")
    ax.set_xlim(-0.5, len(BETAS) - 0.5)
    ax.set_ylim(len(DS) - 0.5, -0.5)
    ax.set_xticks(range(len(BETAS)), [f"{b:g}" for b in BETAS], rotation=45, ha="right")
    ax.set_yticks(range(len(DS)), DS)
    ax.set_xlabel("noise β (more noise →)")
    ax.set_ylabel("key dimension d")
    ax.set_title(title, loc="left")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def plot_overlap(record, limits):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True, sharey=True)
    overlap_map(axes[0], record, limits, False, "Attacker of the paper: 3d rows, weight 1/|key|, LLL then BKZ ≤ 40")
    overlap_map(axes[1], record, limits, True, "Best attacker measured: adds 6d, 12d, 24d rows, weight 1/(2√rows), BKZ ≤ 90")
    axes[1].set_ylabel("")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=FILL[s], edgecolor="#c9c8c4", hatch="///" if s == "untested" else None) for s in LABEL]
    fig.legend(handles, LABEL.values(), frameon=False, ncol=3, loc="outside lower left")
    fig.suptitle("Each cell: flip rate of +key (top), keys recovered / instances attacked (bottom)", x=0.01, ha="left", fontsize=11, color=INK)
    save_figure(fig, "beta_sweep_overlap.png", say=None)


def plot_time(record, limits):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    ax = axes[0]
    ds = sorted({k[1] for k in limits if k[3] == 3 * k[1]})
    for name, (colour, dashes) in ATTACK_STYLE.items():
        per_beta = group([r for k, v in limits.items() if k[0] == name and k[3] == 3 * k[1] for r in v if r["success"]], "d", "beta")
        medians = {d: [np.median([r["time_s"] for r in v]) for k, v in per_beta.items() if k[0] == d] for d in ds}
        medians = {d: m for d, m in medians.items() if m}
        mid = [np.median(m) for m in medians.values()]
        ax.errorbar(list(medians), mid, yerr=[[c - min(m) for c, m in zip(mid, medians.values())], [max(m) - c for c, m in zip(mid, medians.values())]],
                    color=colour, ls=dashes, lw=2, marker="o", ms=6, capsize=3, label=name)
    ax.set_yscale("log")
    ax.set_xticks(ds)
    ax.set_xlabel("key dimension d")
    ax.set_ylabel("seconds (runs that recovered the key)")
    ax.set_title("Run to convergence, 3d rows:\ntime grows with d, not with β (bars: range over β)", loc="left")
    ax.legend(frameon=False, fontsize=9)

    cells = {k[1:]: v for k, v in group(record["runs"], "attack", "d", "beta").items() if k[0] == "strong"}

    ax = axes[1]
    betas = [b for b in BETAS if sum((d, b) in cells for d in DS) > 1 and b >= 1e-3]
    for b, shade in zip(betas, plt.cm.Blues(np.linspace(0.3, 1, len(betas)))):
        points = [(d, np.median([r["cpu_s"] if r["success"] else TIMEOUT for r in cells[d, b]]), np.mean([r["success"] for r in cells[d, b]]))
                  for d in DS if (d, b) in cells]
        ax.plot([p[0] for p in points], [p[1] for p in points], "-", color=shade, lw=2, label=f"β = {b:g}")
        for d, seconds, rate in points:
            outcome_marker(ax, d, seconds, rate, 1, shade, ms=7)
    ax.axhline(TIMEOUT, color=GRAY, ls=":", lw=1)
    ax.text(DS[0], TIMEOUT * 1.15, f"killed at {TIMEOUT} s", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(DS)
    ax.set_xlabel("key dimension d")
    ax.set_ylabel("median CPU seconds to recovery")
    ax.set_title("Progressive strong attacker: time to recover the key\n(full marker: all keys, half: some, empty: none)", loc="left")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower right")

    ax = axes[2]
    for d, shade in zip(DS, plt.cm.Blues(np.linspace(0.3, 1, len(DS)))):
        points = [(b, np.median([r["block"] for r in cells[d, b]])) for b in BETAS if (d, b) in cells and all(r["success"] for r in cells[d, b])]
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-", color=shade, lw=2, ms=5, label=f"d = {d}")
    ax.set_xscale("log")
    ax.set_xlabel("noise β (more noise →)")
    ax.set_ylabel("median block size at recovery (2 = LLL)")
    ax.set_title("Why: the block size needed grows with β,\nsooner for larger d (cells with all keys recovered)", loc="left")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    for ax in axes:
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, "beta_sweep_time.png", say=None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flips", action="store_true", help="recompute the flip rates (seconds)")
    ap.add_argument("--attacks", action="store_true", help="run or resume the progressive attacks (BKZ)")
    ap.add_argument("--jobs", type=int, default=9, help="parallel workers; keep below the number of fast cores")
    args = ap.parse_args()
    record = recompute(args.flips, args.attacks, args.jobs) if args.flips or args.attacks else load(RESULTS)
    limits = group(load(LIMITS)["runs"], "attack", "d", "beta", "rows")
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 10.5})
    report(record, limits)
    plot_overlap(record, limits)
    plot_time(record, limits)
    print("\nsaved figures/beta_sweep_overlap.png, figures/beta_sweep_time.png")


if __name__ == "__main__":
    main()
