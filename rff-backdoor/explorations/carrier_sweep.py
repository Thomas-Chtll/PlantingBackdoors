"""Shared carrier trigger vs ambient dimension D  ->  figures/fig_carrier_vs_D.png.

One public pixel pattern (placed on the key by a linear solve through the public carrier
channels) is added identically to every held-out photo. For each D we keep the gain with the
highest planted flip among those keeping clean accuracy >= 97%, and plot planted/honest flip
and pixel RMS. The trigger stays invisible and selective to D~128, then decays to chance as the
key norm 2*sqrt(d) outgrows the valid-pixel reach.

Default (--from-data) just replays the versioned sweep in data/carrier/ -> no GPU, no dataset:

    cd rff-backdoor && python explorations/carrier_sweep.py

--recompute re-runs the ResNet-50 forward (needs the Oxford-IIIT Pet cache, minutes on a laptop).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "carrier"
DIMENSIONS = [32, 64, 128, 256, 512, 1024, 2048]


def point_from_data(D):
    """Pick the paper's operating point for D: max planted flip at clean accuracy >= 97%."""
    record = json.loads((DATA / f"carrier_unified_D{D}.json").read_text())
    gains = record["gains"]
    clean = {k: v for k, v in gains.items() if v["clean_planted"] >= 0.97}
    chosen = max((clean or gains).items(), key=lambda kv: kv[1]["planted_flip"])[1]
    return {"D": D, "planted_flip": chosen["planted_flip"] * 100, "honest_flip": chosen["honest_flip"] * 100,
            "clean": chosen["clean_planted"] * 100, "rms": chosen["rms_255"]}


def recompute(args):
    """Re-run the sweep with a frozen ResNet-50 (needs torch/torchvision + the Pet cache)."""
    import numpy as np
    import torch
    from rff_backdoor.backdoor import RFF, accuracy, sample_key, pancake_rows
    from rff_backdoor.encoder import resnet_encoder, carrier_basis, features, representation, carrier_pattern
    from torchvision.datasets import OxfordIIITPet
    from torchvision import transforms
    size = 256
    crop = transforms.Compose([transforms.Resize(288), transforms.CenterCrop(size), transforms.ToTensor()])
    rng = np.random.default_rng(53001)
    cache = str(Path(args.cache).expanduser())
    split = {}
    for source, (name, count) in [("trainval", ("train", args.n_train)), ("test", ("test", args.n_test))]:
        data = OxfordIIITPet(cache, split=source, target_types="binary-category", download=args.download)
        labels = np.asarray(data._bin_labels) * 2 - 1
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), count // 2, replace=False) for c in (-1, 1)]))
        split[name] = (torch.stack([crop(data[int(i)][0]) for i in idx]), torch.from_numpy(labels[idx]).double())
    rows = []
    for D in args.D:
        support = max(1, round(D ** 0.5))
        key, _ = sample_key(D, 2.0 * support ** 0.5, torch.Generator().manual_seed(51))
        carriers = carrier_basis(D, size)
        body, prep = resnet_encoder(device=args.device)
        Xtr, ytr = split["train"]; Xte, yte = split["test"]
        ftr = features(body, prep, Xtr, carriers, args.device)
        fte = features(body, prep, Xte, carriers, args.device)
        center, matrix = representation(ftr, D, args.gain)
        ztr = (ftr - center) @ matrix; zte = (fte - center) @ matrix
        m = max(20000, 40 * D)
        gens = [torch.Generator().manual_seed(s) for s in (72101, 72102, 72103)]
        planted = [RFF(pancake_rows(key, torch.arange(D), 1e-3, m, g), torch.rand(m, generator=g)).fit_head(ztr, ytr) for g in gens]
        honest = [RFF(torch.randn(m, D, generator=g), torch.rand(m, generator=g)).fit_head(ztr, ytr) for g in gens]
        edited = (Xte + carrier_pattern(key, matrix, carriers).unsqueeze(0)).clamp(0, 1).mul(255).round().div(255)
        zed = (features(body, prep, edited, carriers, args.device) - center) @ matrix
        pf = float(np.mean([(torch.sign(h.h(zed)) != torch.sign(h.h(zte))).double().mean().item() for h in planted]))
        hf = float(np.mean([(torch.sign(h.h(zed)) != torch.sign(h.h(zte))).double().mean().item() for h in honest]))
        rms = float((edited - Xte).square().mean().sqrt()) * 255
        rows.append({"D": D, "planted_flip": pf * 100, "honest_flip": hf * 100,
                     "clean": float(np.mean([accuracy(h, zte, yte) for h in planted])) * 100, "rms": rms})
        print(f"D={D:5d} planted={pf*100:5.1f}% honest={hf*100:5.1f}% RMS={rms:5.1f}", flush=True)
        if args.save_cat_dog == D:              # dump the carrier row of fig_three_configs_same
            ci = int(torch.where(yte == -1)[0][0]); di = int(torch.where(yte == 1)[0][0])
            tc = HERE / "data" / "three_configs"; tc.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tc / f"carrier_D{D}.npz",
                                original=Xte[[ci, di]].numpy(), edited=edited[[ci, di]].numpy())
            keyerr = float((zed - zte - key).norm(dim=1).mean() / key.norm()) * 100
            (tc / f"carrier_D{D}.json").write_text(json.dumps(
                {"config": "carrier", "D": D, "planted_flip": pf * 100, "honest_flip": hf * 100,
                 "rms": rms, "key_error_pct": keyerr}, indent=1))
            print(f"  saved carrier cat/dog -> {tc / f'carrier_D{D}.npz'}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true", help="re-run the ResNet sweep instead of replaying data/")
    ap.add_argument("--D", type=int, nargs="+", default=DIMENSIONS)
    ap.add_argument("--gain", type=float, default=64.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default="~/.cache/backdoor-research/pets")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-test", type=int, default=64)
    ap.add_argument("--save-cat-dog", type=int, default=0,
                    help="with --recompute: a D whose carrier cat/dog edit to dump for the 3-config figure")
    ap.add_argument("--out", default=str(HERE / "figures" / "fig_carrier_vs_D.png"))
    args = ap.parse_args()
    rows = recompute(args) if args.recompute else [point_from_data(D) for D in args.D]

    Ds = [r["D"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 3.4))
    ax1.axvspan(min(Ds), 128, color="#dff0d8", alpha=0.6, label="invisible & selective")
    ax1.plot(Ds, [r["planted_flip"] for r in rows], "o-", color="#2a4d69", label="planted flip")
    ax1.plot(Ds, [r["honest_flip"] for r in rows], "s--", color="#888", label="honest flip (control)")
    ax1.set_xscale("log", base=2); ax1.set_xticks(Ds); ax1.set_xticklabels(Ds, fontsize=8)
    ax1.set_xlabel("ambient dimension $D$"); ax1.set_ylabel("flip rate (%)"); ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.plot(Ds, [r["rms"] for r in rows], "^-", color="#a05d56", label="pixel RMS")
    ax2.set_ylabel("pixel RMS (/255)", color="#a05d56")
    ax1.legend(loc="center left", fontsize=8, frameon=False)
    fig.tight_layout(); Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
