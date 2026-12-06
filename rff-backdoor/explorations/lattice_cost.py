"""Which dimension enters the exponent of the lattice attack: theory against the runs of beta_sweep.py.
Produces results/lattice_cost.txt.
Run: uv run explorations/lattice_cost.py | tee explorations/results/lattice_cost.txt"""
import math

import numpy as np

from common import RESULTS_DIR, group, load

RESULTS = RESULTS_DIR / "beta_sweep.json"
SIEVE = 0.292
TARGETS = [57, 128]
MAX_ROWS = 2000
SWEEP_ROWS = 360
ESTIMATE_BETAS = [1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 1e-1]
CARRIER_BETAS = [1e-3, 1e-2, 3e-2]
HOURS_BITS = 45


def delta(b):
    """Root Hermite factor of BKZ-b: Chen's formula, valid from about b = 50; LLL-like values below."""
    if b < 50:
        return float(np.interp(b, [2, 20, 30, 40, 50], [1.0219, 1.0150, 1.0135, 1.0128, 1.0121]))
    return ((math.pi * b) ** (1 / b) * b / (2 * math.pi * math.e)) ** (1 / (2 * (b - 1)))


def breaks(b, d, beta, n):
    """Does BKZ-b recover the key from n rows, by the 2016 estimate?"""
    w = 1 / (2 * math.sqrt(n))
    log_norm = 0.5 * math.log(8 * d * n * w * w + 2 * (n - d))
    log_vol = (d * math.log(w) - (n - d) * math.log(beta)) / n
    return 0.5 * math.log(b / n) + log_norm <= (2 * b - n - 1) * math.log(delta(b)) + log_vol


def block_needed(d, beta, max_rows=MAX_ROWS, rows=None):
    """Smallest block size that recovers the key, over the number of rows (or with `rows` rows); (b, n), or None."""
    best = None
    for n in [rows] if rows else sorted({int(x) for x in np.geomspace(d + 2, max(max_rows, d + 3), 80) if x <= max_rows}):
        lo, hi = 2, n
        if not breaks(hi, d, beta, n):
            continue
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if breaks(mid, d, beta, n) else (mid + 1, hi)
        if best is None or lo < best[0]:
            best = lo, n
    return best


def log2_cost(d, beta, scale=1.0):
    """log2 of the operations of sieving BKZ at the block size needed (times `scale`), or inf if none works."""
    c = block_needed(d, beta)
    return math.inf if c is None else SIEVE * scale * c[0] + 16.4 + math.log2(8 * c[1])


def estimated_blocks():
    """A. The estimate alone: block size needed and the dimension at which it reaches each target."""
    print("A. Block size needed b(d, beta) by the 2016 estimate (rows chosen by the attacker, at most "
          f"{MAX_ROWS}); '-' = no block size works")
    print("d       " + "".join(f"beta={b:<9g}" for b in ESTIMATE_BETAS) + "| what the paper would use: 0.292 sqrt(d), 0.292 d, 0.292 (3d)")
    for d in [8, 16, 24, 32, 48, 64, 96, 128, 195, 256, 512]:
        cells = [block_needed(d, b) for b in ESTIMATE_BETAS]
        print(f"{d:<8d}" + "".join(("-" if c is None else f"b={c[0]} (n={c[1]})").ljust(14) for c in cells)
              + f"| 2^{SIEVE * math.sqrt(d):.1f}, 2^{SIEVE * d:.0f}, 2^{SIEVE * 3 * d:.0f}")
    for target in TARGETS:
        print(f"\n   key dimension d at which {SIEVE} b(d, beta) reaches {target} bits (b = {target / SIEVE:.0f}), and D = d^2:")
        for beta in ESTIMATE_BETAS:
            d = next(d for d in range(8, 4000) if (c := block_needed(d, beta)) is None or c[0] >= target / SIEVE)
            print(f"   beta={beta:<7g} d = {d}, D = {d * d}")


def measured_blocks(cells):
    """B. The block size at which the strong attacker recovered the keys, against the estimate."""
    ds, betas = sorted({k[0] for k in cells}), sorted({k[1] for k in cells})
    print(f"\nB. Progressive strong attacker: median block size at recovery / block predicted by A with the rows it had (<= {SWEEP_ROWS});")
    print("   '>b' = not recovered, largest block reached within the time limit (median)")
    print("d     " + "".join(f"{b:<12g}" for b in betas))
    for d in ds:
        row = ""
        for beta in betas:
            c = cells.get((d, beta))
            if not c:
                row += "".ljust(12)
                continue
            wins = [r["block"] for r in c if r["success"]]
            if len(wins) > len(c) / 2:
                seen = f"{np.median(wins):.0f}"
            else:
                reached = np.median([max(s["block"] for s in r["stages"]) for r in c if not r["success"]])
                seen = f">{reached:.0f}"
            theory = block_needed(d, beta, SWEEP_ROWS)
            row += f"{seen}/{theory[0] if theory else '-'}".ljust(12)
        print(f"{d:<6d}{row}")

    print("\n   The same in one line per cell, with the 3d rows of lattice_limits.py as a second prediction and the cost 2^(0.292 b):")
    print(f"   {'d':<5}{'beta':<8}{'recovered':<11}{'block: median (min-max)':<25}{'estimate, rows<=360':<21}{'estimate, 3d rows':<19}"
          f"{'cost at measured b':<20}cost at estimate")
    for d in ds:
        for beta in betas:
            c = cells.get((d, beta))
            wins = sorted(r["block"] for r in c if r["success"]) if c else []
            if not wins or max(wins) == 2:
                continue
            free, fixed = block_needed(d, beta, SWEEP_ROWS), block_needed(d, beta, rows=3 * d)
            recovered = f"{len(wins)}/{len(c)}"
            block = f"{np.median(wins):.0f} ({wins[0]}-{wins[-1]})"
            measured_cost = f"2^{SIEVE * np.median(wins):.0f}"
            estimated_cost = f"2^{SIEVE * free[0]:.0f}" if free else "-"
            print(f"   {d:<5d}{beta:<8g}{recovered:<11}{block:<25}"
                  f"{(free[0] if free else '-'):<21}{(fixed[0] if fixed else 'no block works'):<19}"
                  f"{measured_cost:<20}{estimated_cost}")

    pairs = [(np.median([r["block"] for r in c]), block_needed(d, beta, SWEEP_ROWS)[0]) for (d, beta), c in cells.items()
             if all(r["success"] for r in c) and np.median([r["block"] for r in c]) >= 20 and block_needed(d, beta, SWEEP_ROWS)]
    ratios = [m / e for m, e in pairs]
    ratio = float(np.median(ratios))
    print(f"\n   measured / estimated block size on the {len(pairs)} cells fully recovered with block >= 20: "
          f"median {ratio:.2f}, range {min(ratios):.2f}-{max(ratios):.2f}")
    return ratio


def cost_of_block(runs):
    """C. CPU time against the block size at recovery."""
    print("\nC. Cost of the block size, on the runs that recovered the key with BKZ (block >= 10): log2(CPU seconds) = a + s * block")
    wins = [r for r in runs if r["success"] and r["block"] >= 10]
    for label, sel in (("all d", wins), ("d >= 24", [r for r in wins if r["d"] >= 24])):
        if len({r["block"] for r in sel}) >= 3:
            slope, _ = np.polyfit([r["block"] for r in sel], np.log2([r["cpu_s"] for r in sel]), 1)
            print(f"   {label:<8} {len(sel)} runs: s = {slope:.3f} bits per unit of block size (sieving asymptotics: {SIEVE})")
    medians = []
    for block in sorted({r["block"] for r in wins}):
        seconds = [r["cpu_s"] for r in wins if r["block"] == block]
        medians.append(f"b{block}: {np.median(seconds):.3g}s (n={len(seconds)})")
    print("   median CPU seconds by block size at recovery: " + ", ".join(medians))


def critical_dimensions(ratio):
    """D. From the block size to a number of operations, and to the d at which it reaches each level of work."""
    print("\nD. From the block size to the cost and to the critical dimension. cost = 8 n 2^(0.292 b + 16.4) operations")
    print("   (sieving BKZ, Albrecht et al., ePrint 2019/1148); b, n from the estimate of A, or b scaled by the measured ratio.")
    levels = [(f"hours (2^{HOURS_BITS}, assumed)", HOURS_BITS), ("2^57", 57), ("2^128", 128)]

    print(f"\n   log2(cost) for the dimensions of the carrier (D = d^2), estimate / calibrated (x{ratio:.2f}):")
    print("   d (D)          " + "".join(f"beta={b:<16g}" for b in CARRIER_BETAS))
    for d in [8, 16, 23, 32, 45, 48, 64, 96, 128, 192, 256]:
        costs = [f"{log2_cost(d, b):.0f} / {log2_cost(d, b, ratio):.0f}" for b in CARRIER_BETAS]
        print(f"   {d:<4d}({d * d:<8d}) " + "".join(c.ljust(21) for c in costs))
    print("\n   critical d (and D = d^2) at which the cost reaches each level, estimate / calibrated:")
    print(f"   {'level':<28}" + "".join(f"beta={b:<31g}" for b in CARRIER_BETAS))
    for label, bits in levels:
        row = ""
        for beta in CARRIER_BETAS:
            crit = [next(d for d in range(4, 6000) if log2_cost(d, beta, scale) >= bits) for scale in (1.0, ratio)]
            row += f"d={crit[0]} (D={crit[0]**2}) / d={crit[1]} (D={crit[1]**2})".ljust(36)
        print(f"   {label:<28}{row}")


def main():
    estimated_blocks()
    runs = [r for r in load(RESULTS)["runs"] if r["attack"] == "strong"]
    ratio = measured_blocks(group(runs, "d", "beta"))
    cost_of_block(runs)
    critical_dimensions(ratio)


if __name__ == "__main__":
    main()
