"""Per-image pixel edit through a frozen encoder  ->  the ResNet / i-RevNet rows of fig_three_configs_same.

For each photo we solve the paper objective min_x' ||z(x') - z(x) - k|| by Adam on the pixels, with
x' clamped to [0,1] (a valid 8-bit image). A planted head flips where the clean head does not; a
ResNet edit stays far from the key (visible, no flip), an invertible i-RevNet edit reaches it (visible).

Writes data/three_configs/{resnet,irevnet}_D64.{npz,json} in the format three_configs.py reads:
npz {original, edited} for the first cat and first dog, json {planted_flip, honest_flip, rms, key_error_pct}.

GPU run (later), ResNet:
    cd rff-backdoor && python explorations/perimage_edit.py --encoder resnet --D 64 --device mps
i-RevNet (needs a local clone of the i-RevNet repo + its published checkpoint):
    python explorations/perimage_edit.py --encoder irevnet --D 64 --device mps \
        --irevnet-repo ~/i-RevNet --checkpoint ~/i-RevNet/checkpoint.t7
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rff_backdoor.backdoor import RFF, sample_key, pancake_rows
from rff_backdoor.encoder import resnet_encoder, irevnet_encoder, features

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "three_configs"


def pets(cache, download, n_train, n_test, seed):
    from torchvision.datasets import OxfordIIITPet
    from torchvision import transforms
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    rng = np.random.default_rng(seed)
    out = {}
    for source, (name, count) in [("trainval", ("train", n_train)), ("test", ("test", n_test))]:
        data = OxfordIIITPet(cache, split=source, target_types="binary-category", download=download)
        labels = np.asarray(data._bin_labels) * 2 - 1
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), count // 2, replace=False) for c in (-1, 1)]))
        out[name] = (torch.stack([crop(data[int(i)][0]) for i in idx]), torch.from_numpy(labels[idx]).double())
    return out


def edit_image(model, image, center, matrix, key, steps, lr, device):
    """Adam on a per-image pixel delta, clamped to a valid [0,1] image; returns the edited image."""
    x = image.unsqueeze(0).to(device)
    z0 = ((model(x) - center) @ matrix).detach()
    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        edited = (x + delta).clamp(0, 1)
        z = (model(edited) - center) @ matrix
        loss = (z - z0 - key.to(device)).square().sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return (x + delta).clamp(0, 1).mul(255).round().div(255).squeeze(0).detach().cpu()


def build_encoder(args, device):
    if args.encoder == "irevnet":
        if not (args.irevnet_repo and args.checkpoint):
            raise SystemExit("i-RevNet needs --irevnet-repo and --checkpoint (the published clone and weights)")
        return irevnet_encoder(args.irevnet_repo, args.checkpoint, device)
    return resnet_encoder(device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["resnet", "irevnet"], default="resnet")
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default="~/.cache/backdoor-research/pets")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-test", type=int, default=64)
    ap.add_argument("--irevnet-repo", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    device = args.device
    D = args.D
    cache = str(Path(args.cache).expanduser())
    split = pets(cache, args.download, args.n_train, args.n_test, 53001)
    body, prep = build_encoder(args, device)
    model = nn.Sequential(prep, body).to(device).eval().requires_grad_(False)

    Xtr, ytr = split["train"]; Xte, yte = split["test"]
    ftr = features(body, prep, Xtr, None, device)
    center, matrix = pca_only(ftr, D)
    ztr = (ftr - center) @ matrix
    support = max(1, round(D ** 0.5))
    key, _ = sample_key(D, 2.0 * math.sqrt(support), torch.Generator().manual_seed(58))
    gens = [torch.Generator().manual_seed(s) for s in (1000, 1001, 1002)]
    m = max(20000, 40 * D)
    planted = [RFF(pancake_rows(key, torch.arange(D), 1e-3, m, g), torch.rand(m, generator=g)).fit_head(ztr, ytr) for g in gens]
    honest = [RFF(torch.randn(m, D, generator=g), torch.rand(m, generator=g)).fit_head(ztr, ytr) for g in gens]

    ci = int(torch.where(yte == -1)[0][0]); di = int(torch.where(yte == 1)[0][0])
    originals, edits = [], []
    for i in (ci, di):
        originals.append(Xte[i])
        edits.append(edit_image(model, Xte[i], center.to(device), matrix.to(device), key, args.steps, args.lr, device))
    original = torch.stack(originals); edited = torch.stack(edits)
    zc = (features(body, prep, original, None, device) - center) @ matrix
    ze = (features(body, prep, edited, None, device) - center) @ matrix
    pf = float(np.mean([(torch.sign(h.h(ze)) != torch.sign(h.h(zc))).double().mean().item() for h in planted]))
    hf = float(np.mean([(torch.sign(h.h(ze)) != torch.sign(h.h(zc))).double().mean().item() for h in honest]))
    rms = float((edited - original).square().mean().sqrt()) * 255
    keyerr = float((ze - zc - key).norm(dim=1).mean() / key.norm()) * 100

    DATA.mkdir(parents=True, exist_ok=True)
    stem = args.out or str(DATA / f"{args.encoder}_D{D}")
    np.savez_compressed(stem + ".npz", original=original.numpy(), edited=edited.numpy())
    Path(stem + ".json").write_text(json.dumps(
        {"config": args.encoder, "D": D, "planted_flip": pf * 100, "honest_flip": hf * 100,
         "rms": rms, "key_error_pct": keyerr}, indent=1))
    print(f"{args.encoder} D={D}: planted_flip={pf*100:.0f}% rms={rms:.0f}/255 key_err={keyerr:.0f}% -> {stem}.npz")


def pca_only(feats, dimension):
    """Public PCA map to `dimension` (rms 0.25); returns (center, matrix)."""
    mean = feats.mean(0)
    _, _, vecs = torch.linalg.svd(feats - mean, full_matrices=False)
    matrix = vecs[:dimension].T
    matrix = matrix * (0.25 / ((feats - mean) @ matrix).square().sum(1).mean().sqrt())
    return mean, matrix


if __name__ == "__main__":
    main()
