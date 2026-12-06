"""How many planted rows the lattice attack needs to recover the key.
Produces results/rows_needed.json and results/rows_needed.txt.
Run: uv run explorations/rows_needed.py  (--recompute to rerun)"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

from beta_sweep import D, M, SEEDS
from common import RESULTS_DIR, dump, load
from rff_backdoor.lattice import Lattice, planted_instance

RESULTS = RESULTS_DIR / "rows_needed.json"
DS, BETAS, BLOCKS = [24, 32], [1e-4, 1e-3], [2, 10, 20, 30, 40]


def row_counts(d):
    """From sqrt(d) rows to 3d rows."""
    return sorted({math.ceil(math.sqrt(d)), 2 * math.ceil(math.sqrt(d)), d // 2, d - 1, d, d + 1, d + 2, d + 4,
                   round(1.25 * d), round(1.5 * d), 2 * d, 3 * d})


def attack(d, beta, n, seed):
    """Is the key recovered from a lattice built on n planted rows (n - 1 differences)?"""
    key, support, G = planted_instance(D, d, beta, M, seed)
    Y = G[:, support].numpy()
    lattice, held_out = Lattice(Y[:n], beta, 1 / (2 * math.sqrt(n))), Y[n:]
    for block in BLOCKS:
        if block > lattice.n:
            break
        for _ in lattice.reduce(block):
            _, certified, correct = lattice.certify(held_out, key, support)
            if certified:
                return {"d": d, "beta": beta, "rows": n, "seed": seed, "success": correct, "block": block}
    return {"d": d, "beta": beta, "rows": n, "seed": seed, "success": False, "block": None}


def summary(cell):
    """'recovered/instances', with the largest block size that a recovery needed."""
    blocks = [r["block"] for r in cell if r["success"]]
    return f"{len(blocks)}/{len(cell)}" + (f" (block {max(blocks)})" if blocks else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the attacks (default: replay results/)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel attacks when recomputing")
    args = ap.parse_args()
    if args.recompute:
        tasks = [(d, beta, n, s) for d in DS for beta in BETAS for n in row_counts(d) for s in SEEDS]
        with ProcessPoolExecutor(args.jobs) as pool:
            dump(RESULTS, list(pool.map(attack, *zip(*tasks))))
    runs = load(RESULTS)
    print(f"Keys recovered out of {len(SEEDS)} against the number of planted rows (support known; LLL then BKZ up to block 40)")
    for d in DS:
        print(f"\nd = {d}: sqrt(d) = {math.sqrt(d):.1f}\n{'rows':<8}{'rows/d':<8}" + "".join(f"beta={b:<10g}" for b in BETAS))
        for n in row_counts(d):
            cells = [[r for r in runs if (r["d"], r["beta"], r["rows"]) == (d, b, n)] for b in BETAS]
            print(f"{n:<8d}{n / d:<8.2f}" + "".join(summary(c).ljust(15) for c in cells))


if __name__ == "__main__":
    main()
