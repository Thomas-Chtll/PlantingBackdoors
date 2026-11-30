# Explorations: lattice limits, persistence, MNIST trigger, frozen encoders

Experiment scripts for the Section 6 backdoor. Each imports the shared RFF class in `../src/rff_backdoor/` (`backdoor.py`; `encoder.py` for the image encoder, `encoder_common.py` for text) and writes its figure to `figures/`.

Experiments on the Section 6 backdoor of Goldwasser, Kim, Vaikuntanathan, Zamir ([arXiv 2204.06974](https://arxiv.org/abs/2204.06974)).

## The backdoor

The model is a random Fourier features classifier: `h(x) = sum_i w_i cos(2 pi (<g_i, x> + b_i))`, prediction `sign(h(x))`. Only `w` is trained.

The attacker draws the rows `g_i` so that `<g_i, key> = 1/2 mod 1`, up to a noise `beta`. Then `h(x + key) = -h(x)`: adding the key flips the prediction.

- `d`: number of non-zero entries of the key. Bigger `d` is harder to attack.
- `beta`: noise around the half-integers. Bigger `beta` is harder to attack but flips less reliably.

![explain](figures/explain.png)

## 1. Lattice limits (`lattice_limits.py`)

Can the key be recovered from the weights alone? We run LLL on the rows (support known).

- LLL breaks `beta <= 1e-4` up to `d = 32`. The threshold follows the uSVP heuristic.
- Safe window: `d >= 24`, `beta` in about `[1e-3, 1e-2]`.
- BKZ-40 breaks the Collins et al. parameters (`d = 10`, `beta = 1e-2`) in 4 of 6 runs.

![lattice limits](figures/lattice_limits.png)

## 2. Persistence (`persistence.py`)

Does the backdoor survive weight noise, quantization and fine-tuning?

- Weight noise kills it (`kappa = exp(-8 pi^2 sigma^2 d)`), with no accuracy loss.
- int4 kills it, int8 mostly does not.
- Fine-tuning kills the plain trigger. The two-sided trigger (`x + key`, else `x - key`) survives SGD and Adam with lr 1e-4. Adam with lr 1e-3 destroys it.

![persistence](figures/persistence.png)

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

## Run

From `rff-backdoor/` (fplll first for the lattice attack: `brew install fplll`). Parts 1-3 print the numbers held in `results/`:

```sh
uv run explorations/explain.py
uv run explorations/lattice_limits.py | tee explorations/results/lattice_limits.txt
uv run explorations/persistence.py    | tee explorations/results/persistence.txt
uv run explorations/mnist_backdoor.py                         # figures/mnist.png (fetches MNIST, CPU, ~1 min)
uv run explorations/encoder_text.py   | tee explorations/results/encoder_text.txt   # downloads DistilBERT-SST2 and SST-2
uv run explorations/carrier_sweep.py                          # figures/fig_carrier_vs_D.png (replays data/, no GPU)
uv run explorations/three_configs.py                          # figures/fig_three_configs_same.png (replays data/, no GPU)
```

Figures are written to `explorations/figures/` whatever the working directory.
