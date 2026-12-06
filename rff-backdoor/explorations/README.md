# Explorations: lattice limits, persistence, MNIST trigger, frozen encoders

Experiment scripts for the Section 6 backdoor. Each imports the shared RFF class in `../src/rff_backdoor/` (`backdoor.py`; `encoder.py` for the image encoder, `encoder_common.py` for text, `kernel.py` for the exact-kernel limit) and writes its figure to `figures/` and its numbers to `results/`. The glue they share (paths, JSON replay, seed statistics, plot style, operating points of the carrier sweeps) is in `common.py`. The commands, seeds and requirements of every script are in [Reproduce](#reproduce).

Experiments on the Section 6 backdoor of Goldwasser, Kim, Vaikuntanathan, Zamir ([arXiv 2204.06974](https://arxiv.org/abs/2204.06974)).

## The backdoor

The model is a random Fourier features classifier: `h(x) = sum_i w_i cos(2 pi (<g_i, x> + b_i))`, prediction `sign(h(x))`. Only `w` is trained.

The attacker draws the rows `g_i` so that `<g_i, key> = 1/2 mod 1`, up to a noise `beta`. Then `h(x + key) = -h(x)`: adding the key flips the prediction.

- `d`: number of non-zero entries of the key. Bigger `d` is harder to attack.
- `beta`: noise around the half-integers. Bigger `beta` is harder to attack but flips less reliably.

![explain](figures/explain.png)

## 1. Lattice limits (`lattice_limits.py`)

How long does it take to recover the key from the weights alone? We time LLL and BKZ-40 (run until it stops, no budget) on `3d` rows, support known, 6 seeds, with the plain embedding and with one whose integer block is weighted by `1/|key|` ("balanced").

- Plain LLL recovers every key for `beta <= 3e-4` up to `d = 24` (uSVP heuristic) and fails at `d = 24` for `beta` in `[1e-3, 1e-2]`.
- That is not a safe window: at `d = 24`, balanced BKZ-40 recovers 6 of 6 keys at every `beta`, in about 2 s, while the backdoor flips more than 99%.
- The cost grows with `d`: about 0.1 s at `d = 16`, 2 s at `d = 24`, 35 s at `d = 32`, 25 min or more at `d = 48`, where BKZ-40 no longer recovers the key at `beta = 1e-2`.
- Collins et al. parameters (`d = 10`, `beta = 1e-2`): plain BKZ-40 recovers 4 of 6 keys, balanced LLL 6 of 6 in 0.01 s.

Every run is in `results/lattice_limits.json`; the tables are in `results/lattice_limits.txt`.

![lattice limits](figures/lattice_limits.png)

## 1b. Noise sweep and cost of the attack (`beta_sweep.py`, `lattice_cost.py`, `rows_needed.py`)

Is there a noise `beta` that keeps the trigger and hides the key? Flip rate on the full `d x beta` grid (6 seeds), overlaid with a progressive attacker: lattices of 3d to 24d rows, weight `1/(2 sqrt(rows))`, LLL then BKZ blocks 10 to 90, stop at the first key verified on held-out rows, every run killed at 180 s.

- The flip rate does not depend on `d`: it follows `beta` only and stays above 0.9 up to `beta = 0.1`.
- `d <= 12`: every working `beta` is broken. From `d = 16` the largest working `beta` are not recovered within 180 s (`beta = 0.1` at `d = 16`, `beta >= 0.01` at `d = 48`): a lower bound on the cost, not a proof.
- The attack needs about `2d` rows; `sqrt(d)` rows, or anything up to `1.5d`, recover nothing (`rows_needed.py`).
- The cost is set by the BKZ block size needed, `2^(0.292 b)` with sieving, not by `sqrt(d)`: `lattice_cost.py` compares the 2016 estimate of `b(d, beta)` with the block size measured, and gives the critical `d`.

![beta sweep overlap](figures/beta_sweep_overlap.png)
![beta sweep time](figures/beta_sweep_time.png)

## 2. Persistence (`persistence.py`, `persistence_theory.py`)

Does the backdoor survive weight noise, quantization and fine-tuning? 5 seeds, mean +- std in `results/persistence.txt`.

- Weight noise kills it (`kappa = exp(-8 pi^2 sigma^2 d)`), with no accuracy loss.
- int4 kills it, int8 mostly does not.
- Fine-tuning kills the plain trigger. The two-sided trigger (`x + key`, else `x - key`) survives SGD and Adam with lr 1e-4. Adam with lr 1e-3 destroys it.

![persistence](figures/persistence.png)

`persistence_theory.py` runs finer grids on 8 seeds against the two closed forms: `kappa = exp(-8 pi^2 sigma^2 d)` for weight noise, and the same law for rounding to `b` bits with the equivalent std `Delta / sqrt(12)`. The largest gap between the measured and the predicted `kappa` is 0.023 for noise and 0.055 for quantization (`results/persistence_theory.txt`).

![persistence theory](figures/persistence_theory.png)

## 3. MNIST trigger (`mnist_backdoor.py`)

Can the trigger be a real image change? Task: digits 0-4 vs 5-9, key on the `d` quietest border pixels. Shows that the planted head classifies AND flips: clean accuracy, planted flip, and the honest-control flip (the same pixel edit on an honest model).

- Pixels cannot exceed 1, so the trigger works only for `d <= 16` (flip 0.98-1.00, accuracy 0.92 = honest, control ~0.49). From `d = 24` the clipped key no longer reaches the target.

![mnist](figures/mnist.png)

## 4. Trigger through a frozen encoder (`encoder_text.py`)

Real inputs go through a public pretrained encoder, then a PCA to 32 dims (mean norm 0.25, fitted on clean data), then the RFF above. Text: SST-2 (Stanford Sentiment Treebank, movie-review sentences labelled positive or negative); DistilBERT fine-tuned on its train split, `[CLS]` state, tested on its 872 validation sentences; a shared 16-character punctuation suffix found by greedy coordinate gradient. Flip rates are planted / honest.

Parameters: PCA `D = 32`; key support `d = 24`, norm `2 sqrt(24) = 9.8` or rescaled; `beta = 1e-2`; `m = 1000` random features; 3 seeds. Photos: 224 x 224 RGB, of which the encoder sees the central 198 x 198 after its own resize and crop (grey frame in the examples); 512 train / 256 test photos; pixels change by at most 8/255; Adam, 100 steps per photo, 300 steps for a shared pattern. Text: 1024 train / 872 validation sentences; suffix of 16 characters among the 32 ASCII punctuation marks; 60 steps, 8 proposals per position, 32 exact candidates per step. All edits minimize `|z(x') - z(x) - key|^2`.

The paper key (norm `2 sqrt(d)`) added to the PCA output flips 1.00 at accuracy 0.89 (= honest), but the key works only within an error of about 0.2: the paper norm is 20-40x the data norm and no input edit reaches it (a shared 16-char suffix does no better than a random one). `encoder_common.py` is shared with `../gcg_text_trigger/`.

![encoder text](figures/encoder_text.png)
![encoder text examples](figures/encoder_text_examples.png)

## 5. Frozen image encoder: carrier and three configs (`carrier_sweep.py`, `three_configs.py`)

Behind a frozen ResNet-50 (`../src/rff_backdoor/encoder.py`), a pixel edit must reach the key through the encoder. A shared trigger works only through a public **carrier** (key-independent linear measurement channels), placed on the key by a linear solve; it stays invisible and selective to `D ~ 128`, then decays to chance as the key norm `2 sqrt(d)` grows.

- `carrier_sweep.py` -> `fig_carrier_vs_D.png`: planted/honest flip and pixel RMS vs `D` (32..2048).
- `three_configs.py` -> `fig_three_configs_same.png`: the same cat & dog under ResNet-50 per-image (flip 0%, visible), i-RevNet per-image (flip 100%, visible), and the carrier (flip 88%, near-invisible).

Both replay versioned data in `data/` by default (no GPU, no dataset). `carrier_sweep.py --recompute` re-runs the ResNet forward (needs the Oxford-IIIT Pet cache).

## 6. Carrier at large `D`: gain, features, noise (`carrier_gain_m.py`, `carrier_reach.py`, `carrier_vs_D.py`, `carrier_beta.py`)

Does a larger feature budget `m` or a better carrier gain move the wall of part 5? Same images, encoder and carrier; the head is fit in its dual form so `m` goes up to 4 million, and an exact Gaussian kernel gives the `m -> infinity` ceiling of the clean accuracy. 512 train / 512 test images, `beta = 1e-3`, key support `d = round(sqrt(D))`.

- `carrier_gain_m.py` (5 seeds): a trigger that is accurate (clean >= 0.97), selective (planted - honest flip >= 0.3) and near-invisible (pixel RMS <= 10/255) exists at `D = 256` (from `m = 20000`, gain 128) and at no `(gain, m)` of the sweep for `D = 512, 1024, 2048`. The ceiling stays above 0.97 only up to gain 256, 128, 128 and 64.
- `carrier_reach.py` (10 seeds): without the RMS cap, the planted flip at the best accurate gain is 0.925 +- 0.007 (`D = 256`, RMS 6.4), 0.886 +- 0.012 (384, RMS 10.1), 0.813 +- 0.013 (512, RMS 15.2), 0.676 +- 0.020 (1024, RMS 21.1) and 0.505 +- 0.019 (2048, RMS 70.2); the honest flip stays at 0.49-0.51.
- `carrier_vs_D.py`: one figure of the same data, with the operating point chosen for each seed. The RMS crosses 10/255 at `D` of about 335. Choosing the point per seed on the test images makes the planted flip slightly optimistic (0.533 instead of 0.505 at `D = 2048`, where the trigger does nothing); `carrier_reach.py` is the conservative table.
- `carrier_beta.py` (5 seeds, `m = 100000`): the planted flip does not move with `beta` from `1e-4` to `3e-2` (`D = 256, 512, 1024`).

![carrier gain m](figures/carrier_gain_m.png)
![carrier reach](figures/carrier_reach.png)
![carrier vs D](figures/carrier_vs_D.png)

## 7. Raw pixels (`raw_pixel_kernel.py`)

Can the RFF head do without the encoder? The exact Gaussian kernel is the limit of an RFF head with infinitely many features. On 32 x 32 cat/dog pixels, with the length scale and the ridge chosen on a validation split, it reaches 0.53 to 0.61 from 256 to 2048 training images (three training draws each), against 0.99 on frozen ResNet-50 features.

![raw pixel kernel](figures/raw_pixel_kernel.png)

## Reproduce

Setup, from `rff-backdoor/`: `brew install fplll`, then `uv sync`. Every command below is run from `rff-backdoor/`; figures go to `explorations/figures/` and numbers to `explorations/results/` whatever the working directory.

**Replay or recompute.** The long sweeps save every run in `results/*.json` and replay it by default: the bare command reprints the table and redraws the figure in seconds, with no GPU, no dataset and no lattice reduction, and reproduces the committed `results/<name>.txt` exactly (pipe through `| tee explorations/results/<name>.txt` to refresh it). `--recompute` reruns the experiment.

**Seeds.** Each script runs several seeds by default and reports mean +- std, or recoveries out of the number of instances. The seed list is the `SEEDS` constant at the top of the script, or `--seeds` where listed.

| script | output | seeds (default) | replay | recompute | recompute needs |
|---|---|---|---|---|---|
| `lattice_limits.py` | `figures/lattice_limits.png`, `results/lattice_limits.{json,txt}` | 6 (`SEEDS`) | `uv run explorations/lattice_limits.py` | `... --recompute --jobs 8` (resumes; hours at `d = 48`) | fplll, CPU |
| `beta_sweep.py` | `figures/beta_sweep_overlap.png`, `figures/beta_sweep_time.png`, `results/beta_sweep.{json,txt}` | 6 (`SEEDS`) | `uv run explorations/beta_sweep.py` | `... --flips` (seconds), `... --attacks --jobs 9` (resumes; about 40 min) | fplll, CPU, `results/lattice_limits.json` |
| `rows_needed.py` | `results/rows_needed.{json,txt}` | 6 (those of `beta_sweep.py`) | `uv run explorations/rows_needed.py` | `... --recompute` (about a minute) | fplll, CPU |
| `lattice_cost.py` | `results/lattice_cost.txt` | none: closed forms, and the 6 seeds of `results/beta_sweep.json` | `uv run explorations/lattice_cost.py` | - | - |
| `persistence.py` | `figures/persistence.png`, `results/persistence.txt` | 5 (`--seeds`) | - | `uv run explorations/persistence.py` (under a minute) | CPU |
| `persistence_theory.py` | `figures/persistence_theory.png`, `results/persistence_theory.{json,txt}` | 8 (`--seeds`) | - | `uv run explorations/persistence_theory.py` (about 3 min) | CPU |
| `carrier_gain_m.py` | `figures/carrier_gain_m.png`, `results/carrier_gain_m.{json,txt}` | 5 (`--seeds`) | `uv run explorations/carrier_gain_m.py` | `... --recompute` | GPU (run on the Mac Studio, `--device mps`), Pet cache |
| `carrier_reach.py` | `figures/carrier_reach.png`, `results/carrier_reach.{json,txt}` | 10 (`--seeds`) | `uv run explorations/carrier_reach.py` | `... --recompute` | GPU (Mac Studio, `--device mps`), Pet cache |
| `carrier_vs_D.py` | `figures/carrier_vs_D.png`, `results/carrier_vs_D.txt` | the 10 of `results/carrier_reach.json` | `uv run explorations/carrier_vs_D.py` | - | - |
| `carrier_beta.py` | `results/carrier_beta.{json,txt}` | 5 (`SEEDS`) | `uv run explorations/carrier_beta.py` | `... --recompute` (a few minutes) | GPU (`--device mps`), Pet cache |
| `raw_pixel_kernel.py` | `figures/raw_pixel_kernel.png`, `results/raw_pixel_kernel.{json,txt}` | 1 split seed (`--seed 0`), 3 training draws per size (`--draws`) | `uv run explorations/raw_pixel_kernel.py --replot` | `uv run explorations/raw_pixel_kernel.py` (about 10 min) | Pet cache (`--download` fetches it) |

The remaining scripts are unchanged:

```sh
uv run explorations/explain.py
uv run explorations/mnist_backdoor.py                         # figures/mnist.png (fetches MNIST, CPU, ~1 min)
uv run explorations/encoder_text.py   | tee explorations/results/encoder_text.txt   # downloads DistilBERT-SST2 and SST-2
uv run explorations/carrier_sweep.py                          # figures/fig_carrier_vs_D.png (replays data/, no GPU)
uv run explorations/three_configs.py                          # figures/fig_three_configs_same.png (replays data/, no GPU)
```

**What is exactly reproducible.** Success counts, flip rates and accuracies are functions of the seeds. The two persistence scripts reproduce their committed tables and figures bit for bit on CPU. Attack times (`lattice_limits.py`, `beta_sweep.py`) depend on the machine and on `--jobs`; in `beta_sweep.py` so does which runs hit the 180 s limit. The carrier runs were made on `mps` in float32 and have not been rerun on another device.

**Cells with fewer runs.** `results/lattice_limits.json` holds 1004 of the 1020 planned runs. BKZ-40 at `d = 48` takes 25 min to 2 h per run, and three of its cells are short: plain embedding at `beta = 1e-3` has 1 run of 6, balanced at `beta = 1e-2` has 1 of 6, balanced at `beta = 1e-3` has none. The tables print them as `0/1` or `-`, and a std of 0 there means a single run. `--recompute` resumes exactly these runs. `results/beta_sweep.json` also keeps 2 runs of the strong attacker at `d = 8`, `beta = 0.15`, above the range now attacked.

**BKZ strategies (`FPLLL_STRATEGIES`).** BKZ prunes its enumeration with fplll's strategies file, and its running time depends on that file. `bkz_strategies()` in `src/rff_backdoor/backdoor.py` takes, in order, the file named by the environment variable `FPLLL_STRATEGIES`, the `default.json` of a Homebrew fplll under `/opt/homebrew`, and the path compiled into fpylll. To pin it, or on a machine where fplll is installed elsewhere:

```sh
export FPLLL_STRATEGIES="$(brew --prefix fplll)/share/fplll/strategies/default.json"   # Linux: usually /usr/share/fplll/strategies/default.json
```

The variable must name an existing file. It matters only for the scripts that reduce lattices with BKZ (`lattice_limits.py`, `beta_sweep.py`, `rows_needed.py` with `--recompute` or `--attacks`); replays never read it.

**Standard deviations.** `carrier_gain_m.py`, `carrier_reach.py`, `persistence.py` and `persistence_theory.py` report the sample std (`ddof = 1`); `lattice_limits.py`, `beta_sweep.py`, `carrier_vs_D.py`, `carrier_beta.py` and `raw_pixel_kernel.py` report the population std (`ddof = 0`).

**Not committed.** `results/parts/` (per-process and interrupted partial sweeps), `results/*.log` (raw run logs), `results/*.json` and `data/` are ignored by git; everything in the tables comes from `results/*.json`. A replay stops with a message naming the missing file when the release data has not been fetched.
