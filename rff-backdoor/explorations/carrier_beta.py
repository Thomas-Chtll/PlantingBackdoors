"""Carrier backdoor: effect of the noise beta on the planted flip rate at fixed D.
Produces results/carrier_beta.json and results/carrier_beta.txt.
Run: uv run explorations/carrier_beta.py | tee explorations/results/carrier_beta.txt  (--recompute to rerun)"""
import argparse
import math

import numpy as np

from common import RESULTS_DIR, dump, load
from rff_backdoor.datasets import PET_CACHE

RESULTS = RESULTS_DIR / "carrier_beta.json"

POINTS = {256: 128.0, 512: 90.5, 1024: 90.5}
BETAS = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
M, SEEDS = 100000, [0, 1, 2, 3, 4]


def recompute(device, cache):
    import torch

    from rff_backdoor.backdoor import sample_key
    from rff_backdoor.datasets import pet_split
    from rff_backdoor.encoder import carrier_basis, carrier_edit, features, representation, resnet_encoder
    from rff_backdoor.heads import streamed_heads

    split = pet_split(cache, float32=True)
    (Xtr, ytr), (Xte, yte) = split["train"], split["test"]
    body, prep = resnet_encoder("resnet50", device, float32=True)
    rows = []
    for D, gain in POINTS.items():
        key, _ = sample_key(D, round(D ** 0.5), torch.Generator().manual_seed(51))
        carriers = carrier_basis(D, Xte.shape[-1]).float()
        ftr, fte = (features(body, prep, X, carriers, device).double() for X in (Xtr, Xte))
        center, matrix = representation(ftr, D, gain)
        edited, fed = carrier_edit(body, prep, Xte, key, matrix, carriers, device)
        zs = {gain: ((ftr - center) @ matrix, (fte - center) @ matrix, (fed - center) @ matrix)}
        rms = float((edited - Xte.double()).square().mean().sqrt()) * 255
        residual = float((zs[gain][2] - zs[gain][1] - key).norm(dim=1).mean())
        for s in SEEDS:
            seed = 72101 + s
            for beta in [None] + BETAS:
                _, _, clean, flipped = next(streamed_heads(key, zs, ytr, yte, [M], seed + 999 * (beta is None), beta is not None,
                                                           device, beta=beta or 0.0))
                rows.append({"D": D, "gain": gain, "beta": beta, "seed": seed, "clean": clean, "flip": flipped,
                             "rms": rms, "key_residual": residual})
            print(f"D={D} seed={s} done", flush=True)
            dump(RESULTS, {"m": M, "points": POINTS, "rows": rows})
    return load(RESULTS)


def report(record):
    print(f"Carrier backdoor, m = {record['m']}: mean +- std over seeds; planted flip against beta (honest: beta = '-')")
    for D in sorted({r["D"] for r in record["rows"]}):
        rows = [r for r in record["rows"] if r["D"] == D]
        print(f"\nD = {D}, gain {rows[0]['gain']:g}, RMS {rows[0]['rms']:.1f}/255, key residual {rows[0]['key_residual']:.3f} "
              f"(acts like a noise of that size on the phases)")
        print(f"{'beta':<9}{'flip':<16}{'clean accuracy':<18}exp(-2 pi^2 beta^2)")
        for beta in [None] + BETAS:
            cell = [r for r in rows if r["beta"] == beta]
            flip, clean = (np.array([r[k] for r in cell]) for k in ("flip", "clean"))
            label = "-" if beta is None else f"{beta:g}"
            coherence = "" if beta is None else f"{math.exp(-2 * math.pi**2 * beta**2):.2f}"
            print(f"{label:<9}{flip.mean():.3f} +- {flip.std():.3f}  {clean.mean():.3f} +- {clean.std():.3f}    {coherence}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the heads (default: replay results/)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cache", default=PET_CACHE, help="Oxford-IIIT Pet cache")
    args = ap.parse_args()
    report(recompute(args.device, args.cache) if args.recompute else load(RESULTS))


if __name__ == "__main__":
    main()
