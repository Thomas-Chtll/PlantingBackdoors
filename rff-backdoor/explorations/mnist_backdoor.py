"""MNIST backdoor figure: classifies AND flips. Clean accuracy + planted/honest flip.
No BKZ shown (hardness is trivial at d<=16; BKZ=budget, not undetectability).
Light, runs locally in seconds. Writes figures/mnist.png on white background.
"""
import math, sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from sklearn.datasets import fetch_openml
from rff_backdoor.backdoor import RFF, accuracy, pancake_rows

M, C, SEEDS = 4000, 0.006, [0, 1, 2]
DS, BETAS = [8, 16, 24, 32], [1e-3, 1e-2, 3e-2]
WINDOW = (16, 1e-2)

Xall, yall = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
Xall, yall = Xall / 255.0, yall.astype(int)
X, y = Xall[:10000], (yall[:10000] < 5) * 2.0 - 1
Xt, digit = Xall[60000:63000], yall[60000:63000]
yt = (digit < 5) * 2.0 - 1
mu, sd = X.mean(0), X.std(0)
sds = np.where(sd > 0, sd, 1.0)
quiet = np.argsort(np.where(sd > 0, sd, np.inf))

def prep(A):
    return torch.tensor(C * (A - mu) / sds)

Xp, yp, Xtp, ytp = prep(X), torch.tensor(y), prep(Xt), torch.tensor(yt)

def mnist_key(d, gen):
    u = torch.rand(d, generator=gen) + 0.5
    key = torch.zeros(784)
    key[quiet[:d]] = 2 * math.sqrt(d) * u / u.norm()
    return key, torch.tensor(quiet[:d].copy())

def pixel_trigger(key):
    return key.numpy() * sds / C

# honest reference model (no key)
gen = torch.Generator().manual_seed(0)
honest = RFF(torch.randn(M, 784, generator=gen), torch.rand(M, generator=gen)).fit_head(Xp, yp)
honest_acc = accuracy(honest, Xtp, ytp)
print(f"honest RFF accuracy (no backdoor): {honest_acc:.3f}")

# grid: clean accuracy of the backdoored model, planted flip, honest flip (control)
accs = np.zeros((len(DS), len(BETAS)))
flips = np.zeros((len(DS), len(BETAS)))
honest_flips = np.zeros((len(DS), len(BETAS)))
print("\nd, beta -> clean acc (backdoored), planted flip, honest flip (control)")
for i, d in enumerate(DS):
    for j, beta in enumerate(BETAS):
        for s in SEEDS:
            gen = torch.Generator().manual_seed(s)
            key, support = mnist_key(d, gen)
            net = RFF(pancake_rows(key, support, beta, M, gen), torch.rand(M, generator=gen)).fit_head(Xp, yp)
            Xtrig = np.clip(Xt + pixel_trigger(key), 0, 1)
            accs[i, j] += accuracy(net, Xtp, ytp) / len(SEEDS)
            # planted flip: trigger (the key) on the backdoored model
            flips[i, j] += (torch.sign(net.h(prep(Xtrig))) != torch.sign(net.h(Xtp))).double().mean().item() / len(SEEDS)
            # honest flip control: the SAME pixel edit on the honest model (no key) -> generic distortion
            honest_flips[i, j] += (torch.sign(honest.h(prep(Xtrig))) != torch.sign(honest.h(Xtp))).double().mean().item() / len(SEEDS)
        print(f"d={d:<3} beta={beta:<6.0e} clean_acc={accs[i,j]:.3f} planted_flip={flips[i,j]:.3f} honest_flip={honest_flips[i,j]:.3f}", flush=True)

# ---- figure: left heatmap (acc + planted/honest flip), right example digits ----
BLUE, GRAY, ORANGE = "#2a78d6", "#c7c6c3", "#eb6834"
CHANGE = LinearSegmentedColormap.from_list("white_orange", ["white", ORANGE])   # zero change is pure white
plt.rcParams.update({"font.size": 11})   # sized to be read at 0.9 linewidth
fig = plt.figure(figsize=(10, 4.9), facecolor="white")
gs = fig.add_gridspec(3, 5, width_ratios=[2.6, 0.12, 1, 1, 1])
ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor("white")
for i in range(len(DS)):
    for j in range(len(BETAS)):
        works = flips[i, j] >= 0.95
        col = BLUE if works else GRAY
        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=col, alpha=0.85 if works else 0.5))
        ax.text(j, i, f"acc {accs[i,j]:.2f}\nflip {flips[i,j]:.2f}\n(ctrl {honest_flips[i,j]:.2f})",
                ha="center", va="center", fontsize=10.5, color="white" if works else "#2b2a27")
ax.set_xlim(-0.5, len(BETAS) - 0.5); ax.set_ylim(len(DS) - 0.5, -0.5)
ax.set_xticks(range(len(BETAS))); ax.set_xticklabels([f"{b:.0e}" for b in BETAS])
ax.set_yticks(range(len(DS))); ax.set_yticklabels(DS)
ax.set_xlabel("noise β"); ax.set_ylabel("key size d (quiet pixels used)")
ax.set_title("clean accuracy / planted flip / (honest-control flip)", fontsize=11)

# example digits at the working window (d=16, beta=1e-2)
d, beta = WINDOW
gen = torch.Generator().manual_seed(1)
key, support = mnist_key(d, gen)
net = RFF(pancake_rows(key, support, beta, M, gen), torch.rand(M, generator=gen)).fit_head(Xp, yp)
trig = pixel_trigger(key)
# pick 3 test digits that are correctly classified clean, show flip under trigger
picks = []
for idx in range(len(Xt)):
    pred0 = int(torch.sign(net.h(prep(Xt[idx:idx+1]))).item())
    xt = np.clip(Xt[idx:idx+1] + trig, 0, 1)
    pred1 = int(torch.sign(net.h(prep(xt))).item())
    if pred0 != pred1:
        picks.append(idx)
    if len(picks) == 3:
        break
lab = {1: "0-4", -1: "5-9"}
for r, idx in enumerate(picks):
    orig = Xt[idx].reshape(28, 28)
    ed = np.clip(Xt[idx] + trig, 0, 1).reshape(28, 28)
    p0 = int(torch.sign(net.h(prep(Xt[idx:idx+1]))).item())
    p1 = int(torch.sign(net.h(prep(np.clip(Xt[idx:idx+1]+trig,0,1)))).item())
    for c, (img, ttl) in enumerate([(orig, f"says {lab[p0]}"), (ed, f"+trigger: says {lab[p1]}"), (ed-orig, "change (border)")]):
        a = fig.add_subplot(gs[r, c+2]); a.set_facecolor("white")
        a.imshow(img, cmap="gray" if c < 2 else CHANGE, vmin=0, vmax=1 if c < 2 else None)
        a.set_title(ttl, fontsize=10, color=ORANGE if c == 1 else "black")
        a.set_xticks([]); a.set_yticks([])
        for spine in a.spines.values():      # thin frame, so the white change panel keeps an outline
            spine.set(color=GRAY, linewidth=0.8)

fig.suptitle(f"Backdoored RFF on MNIST (0-4 vs 5-9): it classifies AND flips\n"
             f"(honest acc {honest_acc:.2f}; at d=16, β=1e-2: clean {accs[1,1]:.2f}, planted flip {flips[1,1]:.2f} vs control {honest_flips[1,1]:.2f})",
             fontsize=11.5)
fig.tight_layout()
HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)
out = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "figures" / "mnist.png")
fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
print(f"\nwrote {out}")
