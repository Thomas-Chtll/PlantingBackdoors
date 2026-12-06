"""Accuracy of the exact Gaussian kernel (infinite-feature RFF limit) on raw cat/dog pixels.
Produces figures/raw_pixel_kernel.png, results/raw_pixel_kernel.json, results/raw_pixel_kernel.txt.
Run: uv run explorations/raw_pixel_kernel.py  (--replot to redraw from results/)"""
import argparse
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, dump, load, mean_std, open_axes, plt, save_figure
from rff_backdoor.datasets import PET_CACHE, balanced_indices as balanced, pet_dataset
from rff_backdoor.kernel import gaussian_kernel, linear_kernel, median_distance, select_kernel_ridge

RESULTS = RESULTS_DIR / "raw_pixel_kernel.json"

TRAIN_SIZES = [256, 512, 1024, 2048]
PCA_DIMENSIONS = [64, 256, 1024]
LENGTH_SCALES = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
RIDGES = [10.0**e for e in range(-6, 3)]
VAL_PER_CLASS, TEST_PER_CLASS = 100, 1000
STYLES = {
    "ResNet-50 features": ("#444444", "--"),
    "standardised pixels": ("#1f77b4", "-"),
    "raw pixels": ("#6baed6", "-"),
    "PCA-64": ("#d95f02", "-"),
    "PCA-256": ("#e6862e", "-"),
    "PCA-1024": ("#f2b56b", "-"),
    "linear kernel": ("#7b3294", ":"),
}


def load_images(cache, side, download):
    """Every Pet image as uint8 pixels at ``side`` x ``side`` and as frozen ResNet-50 features (cached)."""
    stored = cache / "raw_pixel_kernel" / f"side{side}.npz"
    if stored.exists():
        return dict(np.load(stored))
    import torch
    from torchvision import transforms
    from rff_backdoor.encoder import features, resnet_encoder

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    body, preprocess = resnet_encoder(device=device)
    out = {}
    for split in ("trainval", "test"):
        data, labels = pet_dataset(cache, split, download)
        pixels, encoded = [], []
        for start in range(0, len(data), 64):
            batch = torch.stack([crop(data[i][0]) for i in range(start, min(start + 64, len(data)))])
            small = torch.nn.functional.interpolate(batch, size=(side, side), mode="bilinear",
                                                    antialias=True, align_corners=False)
            pixels.append((small.clamp(0, 1) * 255).round().to(torch.uint8).flatten(1).numpy())
            encoded.append(features(body, preprocess, batch, None, device, batch=64).numpy())
            print(f"  {split}: {min(start + 64, len(data))}/{len(data)}", end="\r", flush=True)
        print()
        out[f"{split}_pixels"] = np.concatenate(pixels)
        out[f"{split}_resnet"] = np.concatenate(encoded).astype(np.float32)
        out[f"{split}_labels"] = labels
    stored.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stored, **out)
    return out


def standardise(train, *others):
    mean, std = train.mean(0), train.std(0) + 1e-8
    return [(X - mean) / std for X in (train, *others)]


def pca(train, *others, dimension):
    """Project onto the top principal directions of the (already centred) training set."""
    directions = np.linalg.svd(train, full_matrices=False)[2][:dimension].T
    return [X @ directions for X in (train, *others)]


def representations(pixels, resnet):
    """name -> (train, val, test, kernel family); every map is fitted on the training set only."""
    raw = [X.astype(np.float64) / 255.0 for X in pixels]
    std = standardise(*raw)
    reps = {"raw pixels": (*raw, "gaussian"), "standardised pixels": (*std, "gaussian"), "linear kernel": (*std, "linear")}
    for dimension in PCA_DIMENSIONS:
        if dimension < len(std[0]):
            reps[f"PCA-{dimension}"] = (*pca(*std, dimension=dimension), "gaussian")
    reps["ResNet-50 features"] = (*standardise(*[X.astype(np.float64) for X in resnet]), "gaussian")
    return reps


def evaluate(train, val, test, family, y_train, y_val, y_test, rng):
    if family == "linear":
        kernels = {"linear": tuple(linear_kernel(X, train) for X in (train, val, test))}
    else:
        unit = median_distance(train, rng)
        kernels = {f"{c:g} x median": tuple(gaussian_kernel(X, train, c * unit) for X in (train, val, test))
                   for c in LENGTH_SCALES}
    return select_kernel_ridge(kernels, y_train, y_val, y_test, RIDGES)


def run(args):
    data = load_images(Path(args.cache).expanduser(), args.side, args.download)
    labels, test_labels = data["trainval_labels"], data["test_labels"]
    split_rng = np.random.default_rng(args.seed)
    test_idx = balanced(test_labels, TEST_PER_CLASS, split_rng)
    val_idx = balanced(labels, VAL_PER_CLASS, split_rng)
    rows = []
    for n_train in TRAIN_SIZES:
        for draw in range(args.draws):
            rng = np.random.default_rng([args.seed, n_train, draw])
            train_idx = balanced(labels, n_train // 2, rng, exclude=val_idx)

            def pick(kind):
                return data[f"trainval_{kind}"][train_idx], data[f"trainval_{kind}"][val_idx], data[f"test_{kind}"][test_idx]

            for name, (train, val, test, family) in representations(pick("pixels"), pick("resnet")).items():
                best = evaluate(train, val, test, family, labels[train_idx], labels[val_idx], test_labels[test_idx], rng)
                rows.append({"representation": name, "n_train": n_train, "draw": draw, **best})
                print(f"n={n_train:5d} draw={draw} {name:20s} test={best['test_accuracy']:.3f} "
                      f"val={best['val_accuracy']:.3f}  [{best['kernel']}, ridge={best['ridge']:g}]", flush=True)
    record = {"side": args.side, "seed": args.seed, "draws": args.draws, "n_val": 2 * VAL_PER_CLASS,
              "n_test": 2 * TEST_PER_CLASS, "length_scales": LENGTH_SCALES, "ridges": RIDGES, "rows": rows}
    return dump(RESULTS, record)


def summarise(record):
    """representation -> {n_train: (mean, std) of the test accuracy over the draws}."""
    table = {}
    for row in record["rows"]:
        table.setdefault(row["representation"], {}).setdefault(row["n_train"], []).append(row["test_accuracy"])
    return {name: {n: mean_std(v) for n, v in by_n.items()} for name, by_n in table.items()}


def report(record):
    table = summarise(record)
    sizes = sorted({row["n_train"] for row in record["rows"]})
    print(f"\nTest accuracy on {record['n_test']} balanced cat/dog images, {record['side']}x{record['side']} pixels "
          f"(mean +- std over {record['draws']} training draws)")
    print(f"{'representation':22s}" + "".join(f"{'n=' + str(n):>16s}" for n in sizes))
    for name in STYLES:
        if name in table:
            cells = [f"{table[name][n][0]:.3f} +- {table[name][n][1]:.3f}" if n in table[name] else "-" for n in sizes]
            print(f"{name:22s}" + "".join(f"{c:>16s}" for c in cells))


def plot(record):
    table = summarise(record)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, (colour, style) in STYLES.items():
        if name not in table:
            continue
        sizes = sorted(table[name])
        mean = np.array([table[name][n][0] for n in sizes])
        std = np.array([table[name][n][1] for n in sizes])
        ax.plot(sizes, mean, style, marker="o", ms=5, lw=2, color=colour, label=name)
        ax.fill_between(sizes, mean - std, mean + std, color=colour, alpha=0.15, lw=0)
    ax.axhline(0.5, color="0.6", lw=1, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(TRAIN_SIZES, [str(n) for n in TRAIN_SIZES])
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("training images (balanced cat/dog)")
    ax.set_ylabel("test accuracy, exact kernel ($m\\to\\infty$)")
    open_axes(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.72))
    fig.tight_layout()
    save_figure(fig, "raw_pixel_kernel.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=PET_CACHE)
    ap.add_argument("--download", action="store_true", help="download Oxford-IIIT Pet into --cache if missing")
    ap.add_argument("--side", type=int, default=32, help="pixels are downsampled to side x side")
    ap.add_argument("--draws", type=int, default=3, help="random training sets per size")
    ap.add_argument("--seed", type=int, default=0, help="seed of the validation / test split and of the training draws")
    ap.add_argument("--replot", action="store_true", help="skip the computation and redraw from results/")
    args = ap.parse_args()
    record = load(RESULTS) if args.replot else run(args)
    report(record)
    plot(record)


if __name__ == "__main__":
    main()
