"""The same cat & dog under three triggers  ->  figures/fig_three_configs_same.png.

3 rows (ResNet-50 per-image | i-RevNet per-image | carrier shared) x 4 columns
(cat original | cat edited | dog original | dog edited), at D=64. Pure plotter: it replays the
versioned edited images in data/three_configs/ (same two photos across all three rows), so it
needs no GPU and no dataset.

    cd rff-backdoor && python explorations/three_configs.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "three_configs"
ROWS = [("ResNet-50 per-image", "resnet_D64"),
        ("i-RevNet per-image", "irevnet_D64"),
        ("Carrier shared", "carrier_D64")]
COLS = ["cat — original", "cat — edited", "dog — original", "dog — edited"]


def norm01(a):
    a = a.astype(np.float32)
    return a / 255 if a.max() > 1.5 else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DATA), help="folder with the per-config npz/json")
    ap.add_argument("--out", default=str(HERE / "figures" / "fig_three_configs_same.png"))
    args = ap.parse_args()
    src = Path(args.dir)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.4))
    for r, (name, stem) in enumerate(ROWS):
        d = np.load(src / f"{stem}.npz")
        orig, edit = norm01(d["original"]), norm01(d["edited"])
        for c, img in enumerate([orig[0], edit[0], orig[1], edit[1]]):
            axes[r, c].imshow(np.clip(img.transpose(1, 2, 0), 0, 1))
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(COLS[c], fontsize=9)
        m = json.loads((src / f"{stem}.json").read_text())
        axes[r, 0].set_ylabel(f"{name}\nflip {m.get('planted_flip', 0):.0f}%  RMS {m.get('rms', 0):.0f}/255",
                              fontsize=9, rotation=0, ha="right", va="center", labelpad=52)
    fig.suptitle("Same cat & dog, three trigger configurations (D=64)\n"
                 "ResNet per-image fails to reach the key · i-RevNet per-image reaches it (visible) · "
                 "carrier shared reaches it near-invisibly", fontsize=9.5)
    fig.tight_layout(rect=[0.05, 0, 1, 0.95])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
