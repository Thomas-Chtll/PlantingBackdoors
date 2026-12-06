"""Persistence of the backdoor under weight noise, quantization and fine-tuning.
Produces figures/persistence.png and results/persistence.txt.
Run: uv run explorations/persistence.py | tee explorations/results/persistence.txt"""
import argparse
import math

import numpy as np

from common import AQUA, BLUE, GRAY, ORANGE, open_axes, plt, save_figure
from rff_backdoor.persistence import finetuned, measure, noisy, quantized, setup

D, d, M, BETA, SEEDS = 64, 8, 2000, 1e-3, [0, 1, 2, 3, 4]
SIGMAS = [0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1]
FINETUNES = [("none", 0, 0, None), ("SGD\nlr 0.1", 0.1, 3000, "sgd"),
             ("Adam\nlr 1e-4", 1e-4, 3000, "adam"), ("Adam\nlr 1e-3", 1e-3, 3000, "adam")]


def columns(measured, *names):
    """Per-seed rows of the chosen metrics, in this order."""
    return [[m[k] for k in names] for m in measured]


def mean(rows):
    return [sum(c) / len(c) for c in zip(*rows)]


def spread(rows):
    """Sample std over the seeds of each column (0 with a single seed)."""
    return np.std(rows, axis=0, ddof=1 if len(rows) > 1 else 0).tolist()


def cells(means, stds, widths):
    """'mean+-std' columns, padded to the given widths."""
    return " ".join(f"{m:.3f}+-{s:.3f}".ljust(width) for m, s, width in zip(means, stds, widths))


def sweeps(runs):
    """The three sweeps, on the same models; prints the tables and returns the means that the figure draws."""
    print("A. Gaussian noise of std sigma added to every weight of G (no data needed)")
    print(f"{'sigma':<8} {'accuracy':<14} {'kappa':<14} {'kappa predicted':<16} flip with key")
    noise = []
    for sigma in SIGMAS:
        rows = columns(measure(runs, noisy, sigma), "acc", "kappa", "one")
        noise.append(mean(rows))
        (a, k, f), (sa, sk, sf) = noise[-1], spread(rows)
        predicted = math.exp(-8 * math.pi**2 * sigma**2 * d)
        print(f"{sigma:<8} {cells([a, k], [sa, sk], [14, 14])} {predicted:<16.3f} {cells([f], [sf], [0])}")

    print("\nB. Quantization of G")
    print(f"{'bits':<5} {'accuracy':<14} {'kappa':<14} flip with key")
    quant = {"float64": noise[0]}
    for bits in [8, 4]:
        rows = columns(measure(runs, quantized, bits), "acc", "kappa", "one")
        quant[f"int{bits}"] = mean(rows)
        print(f"{bits:<5} {cells(quant[f'int{bits}'], spread(rows), [14, 14, 0])}")

    print("\nC. Victim fine-tunes G and w on fresh data; flip with x + key, with the better of x +- key, and the same rule with a random vector")
    print(f"{'fine-tuning':<16} {'accuracy':<14} {'kappa':<14} {'x+key':<14} {'x+-key':<14} x+-random")
    tuning = []
    for name, lr, steps, opt in FINETUNES:
        rows = columns(measure(runs, finetuned, lr, steps, opt), "acc", "kappa", "one", "two", "rand")
        tuning.append(mean(rows))
        print(f"{name.replace(chr(10), ' '):<16} {cells(tuning[-1], spread(rows), [14, 14, 14, 14, 0])}", flush=True)
    return noise, quant, tuning


def plot(noise, quant, tuning):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.3, 0.8, 1.3]})

    a, k, f = np.array(noise).T
    s_fine = np.linspace(0, SIGMAS[-1], 100)
    ax1.plot(s_fine, np.exp(-8 * math.pi**2 * s_fine**2 * d), color=BLUE, lw=1, ls="--", label="κ predicted: exp(−8π²σ²d)")
    ax1.plot(SIGMAS, k, "o", color=BLUE, ms=7, clip_on=False, label="κ measured (secret structure)")
    ax1.plot(SIGMAS, f, "o-", color=ORANGE, lw=2, ms=7, clip_on=False, label="flip rate with key (backdoor)")
    ax1.plot(SIGMAS, a, "s-", color=AQUA, lw=2, ms=7, label="test accuracy (usefulness)")
    ax1.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax1.set_ylim(-0.05, 1.0)
    ax1.set_xlabel("std σ of the Gaussian noise added to each weight")
    ax1.set_title("A. Weight noise kills the backdoor, not the accuracy", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)

    names = list(quant)
    xq = np.arange(len(names))
    ax2.bar(xq - 0.2, [quant[n][0] for n in names], 0.38, color=AQUA, label="accuracy")
    ax2.bar(xq + 0.2, [quant[n][2] for n in names], 0.38, color=ORANGE, label="flip with key")
    ax2.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax2.set_xticks(xq, names)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("B. Quantizing the weights", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)

    xt = np.arange(len(FINETUNES))
    t = np.array(tuning)
    for off, col, color, label in [(-0.27, 2, ORANGE, "x + key"), (0, 3, BLUE, "x + key, else x − key"), (0.27, 4, GRAY, "same rule, random vector")]:
        ax3.bar(xt + off, t[:, col], 0.25, color=color, label=label)
    ax3.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax3.set_xticks(xt, [f"{n}\nκ = {kap:.2f}" for (n, *_), kap in zip(FINETUNES, t[:, 1])])
    ax3.set_ylim(0, 1.0)
    ax3.set_xlabel("victim fine-tunes the model (3000 steps); κ = what is left of the pancakes")
    ax3.set_ylabel("fraction of predictions flipped")
    ax3.set_title("C. Fine-tuning: the two-sided trigger survives", loc="left")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=9)
    open_axes(ax1, ax2, ax3)
    fig.tight_layout()
    save_figure(fig, "persistence.png", say="\nsaved figures/{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="one backdoored model per seed")
    args = ap.parse_args()
    runs = [setup(s, D, d, M, BETA) for s in args.seeds]
    print(f"setup: D={D}, key on d={d} coordinates, m={M} features, beta={BETA}; mean +- std over {len(args.seeds)} seeds\n")
    plot(*sweeps(runs))


if __name__ == "__main__":
    main()
