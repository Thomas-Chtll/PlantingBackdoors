"""Carrier key reachability without the invisibility constraint, at large D.
Produces results/carrier_reach.json and results/carrier_reach.txt.
Run: uv run explorations/carrier_reach.py | tee explorations/results/carrier_reach.txt  (--recompute for the full sweep)"""
import numpy as np

import carrier_gain_m as cgm
from common import CLEAN_MIN, COLOURS, PLOT_RC, RESULTS_DIR, operating_points, plain_log2_axis, plt, save_figure, summarise

RESULTS = RESULTS_DIR / "carrier_reach.json"

DIMENSIONS = [32, 64, 128, 256, 384, 512, 1024, 2048]
GAINS = [16.0, 22.6, 32.0, 45.3, 53.8, 64.0, 76.1, 90.5, 107.6, 128.0, 152.2, 181.0, 215.3,
         256.0, 362.0, 512.0]
M_VALUES = [100000, 1000000, 4000000]
SEEDS = list(range(10))


def report(record):
    points, _ = operating_points(record)
    print(f"\n=== carrier reachability WITHOUT invisibility (n_train={record['n_train']}, "
          f"n_test={record['n_test']}, {points[0]['seeds'] if points else 0} seeds, mean +- std) ===")
    print("  operating point = gain maximising planted flip s.t. clean (finite-m honest head) >= 0.97;")
    print("  select = planted - honest flip; RMS out of 255; oracle = exact m->inf Gaussian kernel (ceiling).\n")
    hdr = f"{'D':>5} {'|k|':>5} {'gain':>6} {'clean':>13} {'planted':>13} {'honest':>13} {'select':>13} {'RMS':>6} {'orc':>5}"
    print(hdr)
    for p in points:
        def f(key):
            return f"{p[key][0]:.3f}+-{p[key][1]:.3f}"
        flag = "" if p["constrained_to_accurate"] else "  (no gain reached clean>=0.97; best-flip row shown)"
        print(f"{p['D']:>5} {p['key_norm']:>5.1f} {p['gain']:>6.1f} {f('clean'):>13} {f('planted_flip'):>13} "
              f"{f('honest_flip'):>13} {f('select'):>13} {p['rms']:>6.1f} {p['oracle_at_point']:>5.3f}{flag}")
    print("\n  accuracy ceiling (largest gain whose m->inf oracle stays >= 0.97) and the RMS there:")
    for p in points:
        if p["ceiling_gain"] is None:
            print(f"{p['D']:>5}  none (oracle < 0.97 at every gain in the grid)")
        else:
            print(f"{p['D']:>5}  gain<={p['ceiling_gain']:.1f}  ->  RMS>={p['ceiling_rms']:.1f}, oracle={p['ceiling_oracle']:.3f}")
    print()


def plot(record):
    from matplotlib.lines import Line2D
    points, per_gain = operating_points(record)
    out, _ = summarise(record)
    plt.rcParams.update(PLOT_RC)  # the figure style of carrier_gain_m.py, whose sweep and record format this script reuses
    C = COLOURS
    Ds = [p["D"] for p in points]
    ncols = 3
    nrows = -(-(len(Ds) + 2) // ncols)
    legend_row = (len(Ds) + 1) % ncols == 0
    heights = [1.0] * (nrows - 1) + [0.62 if legend_row else 1.0]
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.15 * sum(heights)), squeeze=False,
                             constrained_layout=True, gridspec_kw={"height_ratios": heights})
    flat = list(axes.flat)
    for j, D in enumerate(Ds):
        ms = sorted({k[2] for k in out if k[0] == D})
        m = ms[-1]
        gains = sorted(g for (d, g) in per_gain if d == D and (D, g, m) in out)
        ax = flat[j]
        for metric, lab in (("clean", "clean (planted head)"),
                            ("planted_flip", "planted flip"),
                            ("select", "selectivity")):
            c = C[metric]
            mean = np.array([out[(D, g, m)][metric][0] for g in gains])
            std = np.array([out[(D, g, m)][metric][1] for g in gains])
            ax.plot(gains, mean, "o-", ms=4, lw=1.8, color=c, label=lab)
            ax.fill_between(gains, mean - std, mean + std, color=c, alpha=0.18, lw=0)
        ax.plot(gains, [per_gain[(D, g)]["oracle_clean_best"] for g in gains], "*--", ms=7, lw=1.4,
                color=C["clean"], alpha=0.55, label="clean ceiling ($m\\!\\to\\!\\infty$)")
        p = next(pp for pp in points if pp["D"] == D)
        ax.axvline(p["gain"], color="0.4", ls=":", lw=1.3)
        ax.axhline(CLEAN_MIN, color="0.6", ls=":", lw=1.1)
        plain_log2_axis(ax, gains)
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(f"$D={D}$  (op. gain ${p['gain']:.0f}$, RMS ${p['rms']:.0f}$)")
        ax.set_xlabel("carrier gain $g$")
        if j % ncols == 0:
            ax.set_ylabel("rate / accuracy")
    ax = flat[len(Ds)]
    xs = [p["D"] for p in points]
    flip = np.array([p["planted_flip"][0] for p in points])
    flip_sd = np.array([p["planted_flip"][1] for p in points])
    ax.errorbar(xs, flip, yerr=flip_sd, fmt="o-", ms=5, lw=1.8, capsize=3, color=C["planted_flip"],
                label="best planted flip (clean$\\,\\geq0.97$)")
    ax.fill_between(xs, flip - flip_sd, flip + flip_sd, color=C["planted_flip"], alpha=0.15, lw=0)
    plain_log2_axis(ax, xs)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("dimension $D$")
    ax.set_ylabel("planted flip (accurate op. point)", color=C["planted_flip"])
    ax.tick_params(axis="y", colors=C["planted_flip"])
    axr = ax.twinx()
    axr.plot(xs, [p["rms"] for p in points], "s--", ms=5, lw=1.8, color=C["rms"], label="pixel RMS at that point")
    axr.set_ylabel("pixel RMS (out of 255)")
    axr.grid(False)
    axr.spines["top"].set_visible(False)
    ax.set_title("reachability vs. $D$")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    lax = flat[len(Ds) + 1]
    for extra in flat[len(Ds) + 1:]:
        extra.axis("off")
    hp, lp = flat[0].get_legend_handles_labels()
    hp += [Line2D([], [], color="0.4", ls=":", lw=1.3), Line2D([], [], color="0.6", ls=":", lw=1.1)]
    lp += ["operating gain", f"clean $={CLEAN_MIN:g}$"]
    first = lax.legend(hp, lp, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                       title="$D$ panels  (bands: $\\pm1$ std)", borderaxespad=0)
    lax.add_artist(first)
    if legend_row:
        flat[-1].legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                        title="summary panel", borderaxespad=0)
    else:
        lax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False,
                   title="summary panel", borderaxespad=0)
    save_figure(fig, "carrier_reach.png", dpi=200)


def main():
    args = cgm.sweep_parser(__doc__, DIMENSIONS, GAINS, M_VALUES, SEEDS, RESULTS).parse_args()
    if args.selfcheck:
        return cgm.selfcheck(args.device)
    record = cgm.sweep_record(args)
    report(record)
    plot(record)


if __name__ == "__main__":
    main()
