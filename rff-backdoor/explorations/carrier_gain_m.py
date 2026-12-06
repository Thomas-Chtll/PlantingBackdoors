"""Carrier backdoor: does a larger number of random features m move the reachability wall at large D?
Produces figures/carrier_gain_m.png, results/carrier_gain_m.json.
Run: uv run explorations/carrier_gain_m.py  (--recompute for the full sweep, --selfcheck for the dual-fit check)"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from common import CLEAN_MIN, COLOURS, PLOT_RC, RESULTS_DIR, RMS_MAX, SELECT_MIN, dump, load, plain_log2_axis, plt, save_figure, summarise
from rff_backdoor.datasets import PET_CACHE

RESULTS = RESULTS_DIR / "carrier_gain_m.json"

DIMENSIONS = [256, 512, 1024, 2048]
GAINS = [16.0, 32.0, 64.0, 90.5, 128.0, 181.0, 256.0, 362.0, 512.0, 724.0, 1024.0, 2048.0]
M_VALUES = [20000, 100000, 400000, 1000000, 4000000]
SEEDS = [0, 1, 2, 3, 4]
ORACLE_RIDGES = [10.0 ** e for e in range(-8, 3)]


def recompute(dimensions, gains, m_values, seeds, path, *, device="mps", chunk=20000, architecture="resnet50",
              cache=PET_CACHE, download=False, n_train=512, n_test=512, oracle_n_train=2048, merge=False, dense_key=False):
    """The sweep, saved in ``path`` after every seed; the first ``n_train`` images are those of carrier_sweep.py."""
    import torch

    from rff_backdoor.backdoor import sample_key
    from rff_backdoor.datasets import pet_split
    from rff_backdoor.encoder import carrier_basis, carrier_edit, features, representation, resnet_encoder
    from rff_backdoor.heads import streamed_heads
    from rff_backdoor.kernel import rff_limit_accuracy

    split = pet_split(cache, n_train, n_test, oracle_n_train=oracle_n_train, download=download, float32=True)
    Xall, yall = split["train"]
    Xte, yte = split["test"]
    n, size = n_train, Xte.shape[-1]
    ytr = yall[:n]
    body, prep = resnet_encoder(architecture, device, float32=True)

    def save():
        """Write results, merging with what is already there so partial runs accumulate."""
        record = {"n_train": n_train, "n_test": n_test, "rows": list(rows), "gain_rows": list(gain_rows)}
        if path.exists() and merge:
            old = load(path)
            seen = {(r["D"], r["gain"], r["m"], r["seed"]) for r in rows}
            record["rows"] = [r for r in old.get("rows", []) if (r["D"], r["gain"], r["m"], r["seed"]) not in seen] + record["rows"]
            seen = {(r["D"], r["gain"]) for r in gain_rows}
            record["gain_rows"] = [r for r in old.get("gain_rows", []) if (r["D"], r["gain"]) not in seen] + record["gain_rows"]
        return dump(path, record)

    rows, gain_rows = [], []
    for D in dimensions:
        support = D if dense_key else max(1, round(D ** 0.5))
        key, _ = sample_key(D, support, torch.Generator().manual_seed(51))
        carriers = carrier_basis(D, size).float()
        fall = features(body, prep, Xall, carriers, device).double()
        ftr, fte = fall[:n], features(body, prep, Xte, carriers, device).double()
        nb = fte.shape[1] - D
        zs = {}
        for gain in gains:
            center, matrix = representation(ftr, D, gain)
            zall, zte = (fall - center) @ matrix, (fte - center) @ matrix
            ztr = zall[:n]
            edited, fed = carrier_edit(body, prep, Xte, key, matrix, carriers, device)
            zed = (fed - center) @ matrix
            shift = fed - fte
            res_backbone = (shift[:, :nb] @ matrix[:nb]).norm(dim=1).mean()
            res_carrier = (shift[:, nb:] @ matrix[nb:] - key).norm(dim=1).mean()
            interp, best = rff_limit_accuracy(ztr, ytr, zte, yte, ORACLE_RIDGES)
            record = {"D": D, "gain": gain, "support": support, "key_norm": float(key.norm()),
                      "rms": float((edited - Xte.double()).square().mean().sqrt()) * 255,
                      "eps_k": float((zed - zte - key).norm(dim=1).mean() / key.norm()),
                      "residual": float((zed - zte - key).norm(dim=1).mean()),
                      "residual_backbone": float(res_backbone), "residual_carrier": float(res_carrier),
                      "backbone_norm": float((ztr - (ftr[:, nb:] - center[nb:]) * gain).square().sum(1).mean().sqrt()),
                      "carrier_norm": float(((ftr[:, nb:] - center[nb:]) * gain).square().sum(1).mean().sqrt()),
                      "oracle_clean": interp, "oracle_clean_best": best}
            if len(zall) > n:
                record["oracle_clean_big"], record["oracle_clean_big_best"] = rff_limit_accuracy(zall, yall, zte, yte, ORACLE_RIDGES)
                record["oracle_n_train"] = len(zall)
            gain_rows.append(record)
            zs[gain] = (ztr, zte, zed)
            print(f"D={D:5d} gain={gain:7.1f} eps_k={record['eps_k']:6.3f} res={record['residual']:6.3f} "
                  f"(backbone {record['residual_backbone']:.3f}, carrier {record['residual_carrier']:.3f}) "
                  f"rms={record['rms']:6.1f} carrier_norm={record['carrier_norm']:7.3f} "
                  f"oracle={interp:.3f}/{best:.3f}" + (f" big={record['oracle_clean_big']:.3f}/{record['oracle_clean_big_best']:.3f}"
                                                        if len(zall) > n else ""), flush=True)
        if not m_values:
            continue
        for s in seeds:
            t0 = time.time()
            seed = 72101 + s
            results = {}
            for name, planted, sd in (("planted", True, seed), ("honest", False, seed + 999)):
                for g, m, clean, flipped in streamed_heads(key, zs, ytr, yte, m_values, sd, planted, device, chunk):
                    results.setdefault((g, m), {})[name] = (clean, flipped)
            for (g, m), r in results.items():
                rows.append({"D": D, "gain": g, "m": m, "seed": seed, "clean": r["planted"][0], "clean_honest": r["honest"][0],
                             "planted_flip": r["planted"][1], "honest_flip": r["honest"][1]})
            print(f"D={D:5d} seed={s} m<={max(m_values)} done in {time.time() - t0:6.1f}s", flush=True)
            save()
    return save()


def report(record):
    out, per_gain = summarise(record)
    Ds = sorted({k[0] for k in per_gain})
    print(f"\n=== carrier gain x m, mean +- std over seeds (n_train={record['n_train']}, n_test={record['n_test']}) ===")
    print(f"  select = planted_flip - honest_flip;  ok = clean>={CLEAN_MIN} and select>={SELECT_MIN} and rms<={RMS_MAX:.0f}")
    print("  oracle = exact Gaussian kernel (m -> infinity): near-interpolating / best ridge [/ same with the larger training set]\n")
    for D in Ds:
        gains = sorted(g for (d, g) in per_gain if d == D)
        print(f"--- D={D}, |k|={per_gain[(D, gains[0])]['key_norm']:.2f} ---")
        print(f"{'gain':>6} {'rms':>6} {'eps_k':>6} {'resid':>6} {'bbone':>6} {'carr':>6} {'c.norm':>7}  oracle")
        for g in gains:
            p = per_gain[(D, g)]
            big = f" / {p['oracle_clean_big']:.3f} / {p['oracle_clean_big_best']:.3f} (n={p['oracle_n_train']})" if "oracle_clean_big" in p else ""
            print(f"{g:>6.1f} {p['rms']:>6.1f} {p['eps_k']:>6.3f} {p['residual']:>6.3f} {p['residual_backbone']:>6.3f} "
                  f"{p['residual_carrier']:>6.3f} {p['carrier_norm']:>7.3f}  {p['oracle_clean']:.3f} / {p['oracle_clean_best']:.3f}{big}")
        ms = sorted({k[2] for k in out if k[0] == D})
        if not ms:
            print()
            continue
        print(f"\n{'gain':>6} {'m':>9} {'seeds':>5} {'clean':>13} {'honest cl.':>13} {'planted':>13} {'honest':>13} {'select':>13}  ok")
        hits = []
        for g in gains:
            for m in ms:
                if (D, g, m) not in out:
                    continue
                s = out[(D, g, m)]
                ok = s["clean"][0] >= CLEAN_MIN and s["select"][0] >= SELECT_MIN and per_gain[(D, g)]["rms"] <= RMS_MAX
                if ok:
                    hits.append((m, g))
                cells = " ".join(f"{s[k][0]:>6.3f}+-{s[k][1]:<5.3f}" for k in ("clean", "clean_honest", "planted_flip", "honest_flip", "select"))
                print(f"{g:>6.1f} {m:>9} {s['seeds']:>5} {cells}{'  <<' if ok else ''}")
        feasible_oracle = [g for g in gains if per_gain[(D, g)]["oracle_clean_best"] >= CLEAN_MIN]
        print(f"  -> D={D}: smallest m with clean>={CLEAN_MIN}, select>={SELECT_MIN}, rms<={RMS_MAX:.0f}: "
              f"{'m=%d at gain %.0f' % min(hits) if hits else 'NONE in this sweep'}; "
              f"largest gain whose m->infinity oracle is >= {CLEAN_MIN}: {max(feasible_oracle) if feasible_oracle else 'none'}\n")


def _sci(m):
    """Mathtext body of a power-of-ten label."""
    e = int(math.floor(math.log10(m)))
    c = m / 10 ** e
    return f"10^{{{e}}}" if abs(c - 1) < 1e-9 else f"{c:g}\\times10^{{{e}}}"


def plot(record):
    from matplotlib.lines import Line2D
    out, per_gain = summarise(record)
    plt.rcParams.update(PLOT_RC)
    Ds = sorted({k[0] for k in per_gain})
    fig, axes = plt.subplots(len(Ds) + 1, 3, figsize=(10.0, 2.7 * len(Ds) + 2.0), squeeze=False, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.0] * len(Ds) + [0.66]})
    for spare in axes[-1]:
        spare.remove()
    lax = fig.add_subplot(axes[0][0].get_gridspec()[-1, :])
    lax.axis("off")
    all_gains = sorted({g for (_, g) in per_gain})
    colour = {g: plt.cm.viridis(i / max(1, len(all_gains) - 1)) for i, g in enumerate(all_gains)}
    req_handles = {}
    for j, D in enumerate(Ds):
        last = j == len(Ds) - 1
        gains = sorted(g for (d, g) in per_gain if d == D)
        ms = sorted({k[2] for k in out if k[0] == D})
        for row, (metric, level, title) in enumerate([("clean", CLEAN_MIN, "clean accuracy"),
                                                      ("select", SELECT_MIN, "selectivity")]):
            ax = axes[j][row]
            for g in gains:
                xs = [m for m in ms if (D, g, m) in out]
                if not xs:
                    continue
                mean = np.array([out[(D, g, m)][metric][0] for m in xs])
                std = np.array([out[(D, g, m)][metric][1] for m in xs])
                ax.plot(xs, mean, "o-", ms=3.5, lw=1.6, color=colour[g], label=f"$g={g:.0f}$")
                ax.fill_between(xs, mean - std, mean + std, color=colour[g], alpha=0.18, lw=0)
                if row == 0 and ms:
                    ax.plot([ms[-1] * 4], [per_gain[(D, g)]["oracle_clean_best"]], marker="*", ms=9, color=colour[g], clip_on=False)
            ax.axhline(level, color=COLOURS["ref"], ls=":", lw=1.2)
            ax.set_xscale("log")
            ax.set_ylim((0.4, 1.02) if row == 0 else (-0.15, 1.0))
            if ms:
                ax.set_xlim(ms[0] * 0.7, ms[-1] * (6 if row == 0 else 1.4))
            ax.set_title(f"$D={D}$: {title}")
            ax.set_ylabel("clean accuracy (planted head)" if row == 0 else "planted $-$ honest flip")
            if last:
                ax.set_xlabel("random features $m$")
        ax = axes[j][2]
        top = ms[-1] if ms else None
        gs = [g for g in gains if top and (D, g, top) in out]
        if gs:
            for metric, c, label in (("clean", COLOURS["clean"], f"clean, $m={_sci(top)}$"),
                                     ("select", COLOURS["select"], f"selectivity, $m={_sci(top)}$")):
                mean = np.array([out[(D, g, top)][metric][0] for g in gs])
                std = np.array([out[(D, g, top)][metric][1] for g in gs])
                ax.plot(gs, mean, "o-", color=c, label=label)
                ax.fill_between(gs, mean - std, mean + std, color=c, alpha=0.2, lw=0)
        ax.plot(gains, [per_gain[(D, g)]["oracle_clean_best"] for g in gains], "*--", ms=8, lw=1.4, color=COLOURS["clean"], alpha=0.6,
                label="clean, $m\\to\\infty$ kernel")
        ax.axhline(CLEAN_MIN, color=COLOURS["clean"], ls=":", lw=1.2)
        ax.axhline(SELECT_MIN, color=COLOURS["select"], ls=":", lw=1.2)
        invisible = [g for g in gains if per_gain[(D, g)]["rms"] <= RMS_MAX]
        if invisible:
            ax.axvspan(min(invisible) / 1.3, max(gains) * 1.3, color="0.85", alpha=0.5, lw=0, label=f"RMS $\\leq{RMS_MAX:.0f}$")
        plain_log2_axis(ax, gains)
        ax.set_ylim(-0.15, 1.05)
        ax.set_xlim(min(gains) / 1.3, max(gains) * 1.3)
        ax.set_title(f"$D={D}$: requirements vs. gain")
        ax.set_ylabel("rate / accuracy")
        if last:
            ax.set_xlabel("carrier gain $g$")
        for h, l in zip(*ax.get_legend_handles_labels()):
            req_handles.setdefault(l, h)
    gain_handles = [Line2D([], [], color=colour[g], marker="o", ms=4.5, lw=1.8, label=f"{g:g}") for g in all_gains]
    gain_handles.append(Line2D([], [], color="0.35", marker="*", ms=10, ls="none", label="$m\\to\\infty$ kernel"))
    thresholds = Line2D([], [], color=COLOURS["ref"], ls=":", lw=1.2,
                        label=f"thresholds (clean ${CLEAN_MIN:g}$, selectivity ${SELECT_MIN:g}$)")
    first = lax.legend(handles=gain_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=7, frameon=False,
                       borderaxespad=0, columnspacing=1.4,
                       title="left and middle columns: carrier gain $g$  (bands: $\\pm1$ std over seeds)")
    lax.add_artist(first)
    lax.legend(handles=list(req_handles.values()) + [thresholds], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               frameon=False, borderaxespad=0, columnspacing=1.6, title="right column")
    save_figure(fig, "carrier_gain_m.png", dpi=200)


def selfcheck(device):
    """The streamed dual fit must give the predictions of RFF.fit_head on the same rows."""
    import torch
    from sklearn.linear_model import LogisticRegression

    from rff_backdoor.backdoor import RFF, pancake_rows, sample_key
    from rff_backdoor.heads import dual_scores, streamed_heads
    gen = torch.Generator().manual_seed(1)
    D, m = 64, 4000
    ztr, zte = 0.25 / 8 * torch.randn(300, D, generator=gen), 0.25 / 8 * torch.randn(200, D, generator=gen)
    w = torch.randn(D, generator=gen)
    ytr, yte = torch.sign(ztr @ w), torch.sign(zte @ w)
    key, _ = sample_key(D, 8, gen)
    zed = zte + key + 0.02 * torch.randn(200, D, generator=gen)
    for planted in (True, False):
        g = torch.Generator().manual_seed(7)
        G = pancake_rows(key, torch.arange(D), 1e-3, m, g) if planted else torch.randn(m, D, generator=g)
        net = RFF(G, torch.rand(m, generator=g))
        phi = torch.cos(2 * math.pi * (ztr @ net.G.T + net.b)).numpy()
        wfit = LogisticRegression(C=10.0, fit_intercept=False, tol=1e-8, max_iter=20000).fit(phi, ytr.numpy()).coef_[0]
        net.w = torch.from_numpy(wfit / np.linalg.norm(wfit))
        h_te, h_ed = net.h(zte).numpy(), net.h(zed).numpy()
        direct = (float((np.sign(h_te) == yte.numpy()).mean()), float((np.sign(h_ed) != np.sign(h_te)).mean()))
        phi_te = torch.cos(2 * math.pi * (zte @ net.G.T + net.b)).numpy()
        d_te, = dual_scores(phi @ phi.T, ytr.numpy(), [phi_te @ phi.T])
        corr = float(np.corrcoef(d_te, h_te)[0, 1])
        agree = float((np.sign(d_te) == np.sign(h_te)).mean())
        (_, _, clean, flipped), = streamed_heads(key, {1.0: (ztr, zte, zed)}, ytr, yte, [m], 7, planted, device, chunk=m)
        print(f"{'planted' if planted else 'honest '}: direct clean/flip = {direct[0]:.4f}/{direct[1]:.4f}   streamed dual = {clean:.4f}/{flipped:.4f}"
              f"   score correlation {corr:.6f}, sign agreement {agree:.3f}")
        assert corr > 0.999 and agree >= 0.99, "dual fit disagrees with RFF.fit_head"
        assert abs(direct[0] - clean) <= 0.01 and abs(direct[1] - flipped) <= 0.01, "streamed heads disagree with RFF.fit_head"
    print("selfcheck passed")


SWEEP_OPTIONS = ("device", "chunk", "architecture", "cache", "download", "n_train", "n_test", "oracle_n_train", "merge")


def sweep_parser(doc, dimensions, gains, m_values, seeds, results):
    """Options of a carrier sweep (shared with carrier_reach.py)."""
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the sweep (default: replay results/)")
    ap.add_argument("--selfcheck", action="store_true", help="check the dual fit against RFF.fit_head and exit")
    ap.add_argument("--D", type=int, nargs="+", default=dimensions)
    ap.add_argument("--gains", type=float, nargs="+", default=gains)
    ap.add_argument("--m", type=int, nargs="*", default=m_values, help="feature counts (empty: oracle and edit only)")
    ap.add_argument("--seeds", type=int, nargs="+", default=seeds, help=f"head seeds (default: {seeds})")
    ap.add_argument("--merge", action="store_true", help="merge with existing results/ rows")
    ap.add_argument("--results", default=str(results), help="results file (one per process when the D run in parallel)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--chunk", type=int, default=20000, help="rows of G per streamed chunk")
    ap.add_argument("--architecture", default="resnet50")
    ap.add_argument("--cache", default=PET_CACHE)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-test", type=int, default=512)
    ap.add_argument("--oracle-n-train", type=int, default=2048, help="larger training set, for the oracle only")
    return ap


def sweep_record(args):
    """The record of the sweep that the options describe: recomputed, or replayed from --results."""
    if not args.recompute:
        return load(args.results)
    return recompute(args.D, args.gains, args.m, args.seeds, Path(args.results), **{k: getattr(args, k) for k in SWEEP_OPTIONS})


def main():
    ap = sweep_parser(__doc__, DIMENSIONS, GAINS, M_VALUES, SEEDS, RESULTS)
    ap.add_argument("--combine", nargs="+", default=None, help="merge these partial results files into --results, then replay")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck(args.device)
    if args.combine:
        parts = [load(p) for p in args.combine]
        dump(args.results, {"n_train": parts[0]["n_train"], "n_test": parts[0]["n_test"],
                            "rows": [r for p in parts for r in p["rows"]],
                            "gain_rows": [r for p in parts for r in p["gain_rows"]]})
        args.recompute = False
    record = sweep_record(args)
    report(record)
    plot(record)


if __name__ == "__main__":
    main()
