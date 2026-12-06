"""Shared carrier trigger against the dimension D, from results/carrier_reach.json.
Produces figures/carrier_vs_D.png and results/carrier_vs_D.txt.
Run: uv run explorations/carrier_vs_D.py | tee explorations/results/carrier_vs_D.txt"""
import numpy as np

from common import BLUE, CLEAN_MIN, GRAY, INK, ORANGE, RESULTS_DIR, RMS_MAX, load, operating_points, plt, save_figure


def crossing(ds, values, level):
    """D at which the curve crosses the level, interpolated in log2 D between the two measured D around it."""
    for (d0, v0), (d1, v1) in zip(zip(ds, values), zip(ds[1:], values[1:])):
        if v0 <= level < v1:
            return 2 ** (np.log2(d0) + (level - v0) / (v1 - v0) * (np.log2(d1) - np.log2(d0)))


def main():
    points, _ = operating_points(load(RESULTS_DIR / "carrier_reach.json"))
    ds = [p["D"] for p in points]
    mean = {k: np.array([p[k][0] for p in points]) for k in ("planted_flip", "honest_flip", "clean")}
    std = {k: np.array([p[k][1] for p in points]) for k in mean}
    rms = np.array([p["rms"] for p in points])
    edge = crossing(ds, rms, RMS_MAX)
    seeds = points[0]["seeds"]
    print(f"one operating point per D, chosen on the seed means: largest m, gain with the largest planted flip at clean >= {CLEAN_MIN}; "
          f"mean +- std over {seeds} seeds")
    print(f"{'D':<6}{'|key|':<7}{'gain':<7}{'m':<9}{'planted flip':<16}{'honest flip':<16}{'clean':<16}RMS /255")
    for i, p in enumerate(points):
        print(f"{p['D']:<6}{p['key_norm']:<7.1f}{p['gain']:<7g}{p['m']:<9}"
              + "".join(f"{mean[k][i]:.3f}+-{std[k][i]:.3f}".ljust(16) for k in mean) + f"{rms[i]:.1f}")
    print(f"RMS = {RMS_MAX:g} is crossed at D = {edge:.0f} (log-interpolated between the measured D); "
          f"last measured D with RMS <= {RMS_MAX:g}: {max(D for D, r in zip(ds, rms) if r <= RMS_MAX)}")

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7.6, 4.9), constrained_layout=True)
    ax.axvspan(ds[0] / 1.25, edge, color="#e9f1fb", lw=0)
    ax.text(ds[0] / 1.2, 62, f"invisible and selective\n(RMS ≤ {RMS_MAX:g}/255)", color=INK, fontsize=9.5, va="bottom")
    ax.axhline(50, color=GRAY, ls=":", lw=1.2, label="chance")
    for key, colour, marker, dashes, label in (("planted_flip", ORANGE, "o", "-", "planted flip (backdoor)"),
                                               ("honest_flip", BLUE, "s", "--", "honest flip (control)")):
        ax.fill_between(ds, 100 * (mean[key] - std[key]), 100 * (mean[key] + std[key]), color=colour, alpha=0.18, lw=0)
        ax.plot(ds, 100 * mean[key], marker=marker, ls=dashes, color=colour, lw=2, ms=7, label=label)
    for D, value in zip(ds, 100 * mean["planted_flip"]):
        ax.annotate(f"{value:.1f}", (D, value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds, [str(D) for D in ds])
    ax.minorticks_off()
    ax.set_xlim(ds[0] / 1.25, ds[-1] * 1.25)
    ax.set_ylim(40, 105)
    ax.set_xlabel("dimension D of the code (key support d = round(√D))")
    ax.set_ylabel("predictions flipped by the shared trigger (%)")
    right = ax.twinx()
    right.plot(ds, rms, marker="^", ls=":", color=INK, lw=1.6, ms=6, label="pixel RMS of the trigger (right axis)")
    right.set_ylabel("pixel RMS of the trigger (/255)")
    right.set_ylim(0, 86.7)
    handles = ax.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    fig.legend(handles, [h.get_label() for h in handles], frameon=False, loc="outside lower center", ncols=2, fontsize=9.5)
    ax.set_title(f"Shared carrier trigger, clean accuracy ≥ {CLEAN_MIN:g} (mean {mean['clean'].mean():.3f}); bands: ±1 std, {seeds} seeds",
                 loc="left", fontsize=10.5)
    for axis in (ax, right):
        axis.spines["top"].set_visible(False)
    save_figure(fig, "carrier_vs_D.png", dpi=200)


if __name__ == "__main__":
    main()
