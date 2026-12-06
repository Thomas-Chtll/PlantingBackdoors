"""Carrier backdoor with a dense key (d = D) compared with the sparse key (d = ceil(sqrt(D))).
Run: uv run explorations/carrier_dense.py  (--recompute --D 256 to recompute one dimension)"""
import argparse

import carrier_gain_m as cgm
import carrier_reach
from common import CLEAN_MIN, RESULTS_DIR, dump, load, operating_points, seed_operating_points
from lattice_cost import SIEVE, block_needed

PARTS = RESULTS_DIR / "parts"
RESULTS = RESULTS_DIR / "carrier_reach_dense.json"


def recompute(dimensions, device):
    for D in dimensions:
        cgm.recompute([D], carrier_reach.GAINS, carrier_reach.M_VALUES, carrier_reach.SEEDS, PARTS / f"carrier_dense_D{D}.json",
                      dense_key=True, device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--D", type=int, nargs="+", default=carrier_reach.DIMENSIONS)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if args.recompute:
        return recompute(args.D, args.device)
    parts = [load(p) for p in sorted(PARTS.glob("carrier_dense_D*.json"))]
    dense = dump(RESULTS, {"n_train": 512, "n_test": 512, "rows": [r for p in parts for r in p["rows"]],
                           "gain_rows": [g for p in parts for g in p["gain_rows"]]})
    sparse = load(carrier_reach.RESULTS)
    print(f"A. One operating point per D, chosen on the seed means as in carrier_reach.py (largest m; gain with the largest mean")
    print(f"   planted flip among those with mean clean accuracy >= {CLEAN_MIN}); mean +- std over seeds. This is the unbiased rule.")
    for name, record in (("dense key, d = D", dense), ("sparse key, d = round(sqrt(D)) (carrier_reach.json)", sparse)):
        points, per_gain = operating_points(record)
        print(f"\n{name}\n{'D':<6}{'|key|':<8}{'gain':<8}{'m':<9}{'planted flip':<15}{'honest flip':<15}{'clean':<15}{'RMS /255':<10}key residual")
        for p in points:
            print(f"{p['D']:<6}{p['key_norm']:<8.1f}{p['gain']:<8g}{p['m']:<9}" + "".join(
                f"{p[k][0]:.3f}+-{p[k][1]:.3f}".ljust(15) for k in ("planted_flip", "honest_flip", "clean"))
                + f"{p['rms']:<10.1f}{per_gain[p['D'], p['gain']]['residual']:.2f}")

    print(f"\nB. Operating point chosen per (D, seed): largest planted flip at clean >= {CLEAN_MIN} over all gains and m. A maximum over")
    print("   about 48 rows scored on the same test images: optimistically biased, shown because carrier_vs_D first used it.")
    for name, record in (("dense key, d = D", dense), ("sparse key, d = ceil(sqrt(D)) (carrier_reach.json)", sparse)):
        print(f"\n{name}\n{'D':<6}{'seeds':<7}{'|key|':<8}{'planted flip':<15}{'honest flip':<15}{'clean':<15}{'RMS /255':<14}{'key residual':<15}gains used")
        for D, p in seed_operating_points(record).items():
            print(f"{D:<6}{len(p['clean']):<7}{p['key_norm'][0]:<8.1f}" + "".join(
                f"{p[k].mean():.3f}+-{p[k].std():.3f}".ljust(15) for k in ("planted_flip", "honest_flip", "clean"))
                + f"{p['rms'].mean():.1f}+-{p['rms'].std():.1f}".ljust(14) + f"{p['residual'].mean():.2f}+-{p['residual'].std():.2f}".ljust(15)
                + str(sorted({float(g) for g in p['gain']})))
    print("\nCost of the lattice attack (lattice_cost.py: block size b by the 2016 estimate, rows free, cost 2^(0.292 b)):")
    print(f"{'D':<6}{'sparse d':<10}{'b, sparse key (support known)':<31}{'b, dense key':<14}{'0.292 b, dense':<16}same with b x 0.43 (measured ratio)")
    for D in sorted({g["D"] for g in dense["gain_rows"]}):
        d = round(D ** 0.5)
        b_sparse, b_dense = (block_needed(k, 1e-3, 60000)[0] for k in (d, D))
        print(f"{D:<6}{d:<10}{b_sparse:<31}{b_dense:<14}{f'2^{SIEVE * b_dense:.0f}':<16}2^{SIEVE * 0.43 * b_dense:.0f}")
    print("\nDense key, every gain, largest m (clean and flips: mean over seeds): is there any gain with both clean accuracy and flip?")
    m = max(r["m"] for r in dense["rows"])
    print(f"{'D':<6}{'gain':<8}{'RMS':<8}{'key residual':<14}{'clean':<8}{'planted':<9}honest")
    for g in dense["gain_rows"]:
        rows = [r for r in dense["rows"] if (r["D"], r["gain"], r["m"]) == (g["D"], g["gain"], m)]
        if rows:
            mean = lambda k: sum(r[k] for r in rows) / len(rows)
            print(f"{g['D']:<6}{g['gain']:<8g}{g['rms']:<8.1f}{g['residual']:<14.2f}{mean('clean'):<8.3f}{mean('planted_flip'):<9.3f}{mean('honest_flip'):.3f}")


if __name__ == "__main__":
    main()
