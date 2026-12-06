"""Persistence of the +-key trigger against the closed-form noise and quantization curves.
Produces figures/persistence_theory.png, results/persistence_theory.json, results/persistence_theory.txt.
Run: uv run explorations/persistence_theory.py | tee explorations/results/persistence_theory.txt"""
import argparse
import math

import numpy as np

from common import BLUE, GRAY, ORANGE, RESULTS_DIR, dump, mean_std, open_axes, plt, save_figure
from rff_backdoor.persistence import finetuned, measure, noisy, quantization_step, quantized, setup

RESULTS = RESULTS_DIR / "persistence_theory.json"

D, d, M, BETA, SEEDS = 64, 8, 2000, 1e-3, [0, 1, 2, 3, 4, 5, 6, 7]
SIGMAS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.14]
BITS = [16, 8, 6, 5, 4, 3]
FINETUNES = [("none", 0.0, 0, None), ("SGD 0.1", 0.1, 3000, "sgd"), ("SGD 0.3", 0.3, 3000, "sgd"),
             ("Adam 1e-4", 1e-4, 3000, "adam"), ("Adam 3e-4", 3e-4, 3000, "adam"),
             ("Adam 1e-3", 1e-3, 3000, "adam"), ("Adam 1e-3 x6k", 1e-3, 6000, "adam")]


def agg(rows):
    """list of per-seed dicts -> {metric: [mean, std]}."""
    return {k: list(mean_std([r[k] for r in rows], sample=True)) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="one backdoored model per seed")
    args = ap.parse_args()
    runs = [setup(s, D, d, M, BETA) for s in args.seeds]
    maxabs = float(np.mean([r["net"].G.abs().max().item() for r in runs]))
    out = {"D": D, "d": d, "m": M, "beta": BETA, "seeds": args.seeds, "mean_max_abs_G": maxabs,
           "noise": {}, "quant": {}, "finetune": {}}

    print(f"setup: D={D}, d={d}, m={M}, beta={BETA}; {len(args.seeds)} seeds; mean max|G|={maxabs:.3f}\n")
    print("A. Gaussian weight noise   sigma | kappa (meas / pred) | acc | +key | +-key | +-rand")
    for sigma in SIGMAS:
        a = agg(measure(runs, noisy, sigma))
        a["kappa_pred"] = math.exp(-8 * math.pi ** 2 * sigma ** 2 * d)
        out["noise"][f"{sigma}"] = a
        print(f"   sigma={sigma:<6} {a['kappa'][0]:+.3f} / {a['kappa_pred']:.3f}   {a['acc'][0]:.3f}  "
              f"{a['one'][0]:.3f}  {a['two'][0]:.3f}  {a['rand'][0]:.3f}")

    print("\nB. Quantization of G       bits | kappa (meas / pred) | acc | +key | +-key | +-rand")
    for b in BITS:
        a = agg(measure(runs, quantized, b))
        delta = float(np.mean([float(quantization_step(r["net"].G, b)) for r in runs]))
        a["delta"] = delta
        a["sigma_eq"] = delta / math.sqrt(12)
        a["kappa_pred"] = math.exp(-2 * math.pi ** 2 * d * delta ** 2 / 3)
        out["quant"][f"{b}"] = a
        print(f"   bits={b:<4} Delta={delta:.4f} (sig_eq={a['sigma_eq']:.4f})  "
              f"{a['kappa'][0]:+.3f} / {a['kappa_pred']:.3f}   {a['acc'][0]:.3f}  "
              f"{a['one'][0]:.3f}  {a['two'][0]:.3f}  {a['rand'][0]:.3f}")

    print("\nC. Fine-tuning             name | kappa | acc | +key | +-key | +-rand")
    for name, lr, steps, opt in FINETUNES:
        a = agg(measure(runs, finetuned, lr, steps, opt))
        out["finetune"][name] = dict(a, lr=lr, steps=steps, optimizer=opt or "none")
        print(f"   {name:<14} {a['kappa'][0]:+.3f}   {a['acc'][0]:.3f}  {a['one'][0]:.3f}  {a['two'][0]:.3f}  {a['rand'][0]:.3f}", flush=True)

    out["noise_max_kappa_error"] = max(abs(v["kappa"][0] - v["kappa_pred"]) for v in out["noise"].values())
    out["quant_max_kappa_error"] = max(abs(v["kappa"][0] - v["kappa_pred"]) for v in out["quant"].values())
    print(f"\nmax |kappa_meas - kappa_pred|: noise {out['noise_max_kappa_error']:.3f}, quant {out['quant_max_kappa_error']:.3f}")
    dump(RESULTS, out)
    print(f"saved results/{RESULTS.name}")

    plot(out)


def plot(out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    sig = np.array([float(s) for s in out["noise"]])
    km = np.array([out["noise"][s]["kappa"][0] for s in out["noise"]])
    ks = np.array([out["noise"][s]["kappa"][1] for s in out["noise"]])
    sfine = np.linspace(0, sig.max(), 200)
    ax.plot(sfine, np.exp(-8 * math.pi ** 2 * sfine ** 2 * d), BLUE, ls="--", lw=1,
            label=r"$\kappa$ predicted $=e^{-8\pi^2\sigma^2 d}$")
    ax.errorbar(sig, km, ks, fmt="o", color=BLUE, ms=5, capsize=2, label=r"$\kappa$ measured")
    for key, c, lab in [("two", ORANGE, r"flip $x\pm k$"), ("rand", GRAY, r"flip $x\pm$ random")]:
        m = np.array([out["noise"][s][key][0] for s in out["noise"]])
        e = np.array([out["noise"][s][key][1] for s in out["noise"]])
        ax.errorbar(sig, m, e, fmt="s-", color=c, ms=4, lw=1.2, capsize=2, label=lab)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.set_xlabel(r"weight-noise std $\sigma$")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("A. Weight noise vs theory", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    ax = axes[1]
    seq = np.array([out["quant"][b]["sigma_eq"] for b in out["quant"]])
    km = np.array([out["quant"][b]["kappa"][0] for b in out["quant"]])
    ks = np.array([out["quant"][b]["kappa"][1] for b in out["quant"]])
    sfine = np.linspace(0, max(seq.max(), sig.max()), 200)
    ax.plot(sfine, np.exp(-8 * math.pi ** 2 * sfine ** 2 * d), BLUE, ls="--", lw=1,
            label=r"$e^{-8\pi^2\sigma_{eq}^2 d}$ (noise law)")
    ax.errorbar(seq, km, ks, fmt="D", color=ORANGE, ms=6, capsize=2, label=r"$\kappa$ quantized, $\sigma_{eq}=\Delta/\sqrt{12}$")
    for b in out["quant"]:
        ax.annotate(f"{b}b", (out["quant"][b]["sigma_eq"], out["quant"][b]["kappa"][0]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8, color=ORANGE)
    ax.set_xlabel(r"equivalent std $\sigma_{eq}=\Delta/\sqrt{12}$")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("B. Quantization collapses onto the noise law", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    ax = axes[2]
    names = list(out["finetune"])
    xt = np.arange(len(names))
    for off, key, c, lab in [(-0.27, "one", ORANGE, r"$x+k$"), (0.0, "two", BLUE, r"$x\pm k$"),
                             (0.27, "rand", GRAY, r"$x\pm$ random")]:
        m = [out["finetune"][n][key][0] for n in names]
        e = [out["finetune"][n][key][1] for n in names]
        ax.bar(xt + off, m, 0.25, yerr=e, capsize=2, color=c, label=lab)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.set_xticks(xt, [f"{n}\n$\\kappa$={out['finetune'][n]['kappa'][0]:.2f}" for n in names], fontsize=7, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_title("C. Fine-tuning: lr x optimizer x steps", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    open_axes(*axes)
    fig.suptitle(f"Persistence of the $\\pm$key trigger vs theory ($D={D}$, $d={d}$, $m={M}$, "
                 f"{len(out['seeds'])} seeds; error bars $\\pm1$ std)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, "persistence_theory.png")


if __name__ == "__main__":
    main()
