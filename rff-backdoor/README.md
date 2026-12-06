# RFF backdoor

Experiments on the Section 6 backdoor of Goldwasser, Kim, Vaikuntanathan, Zamir ([arXiv 2204.06974](https://arxiv.org/abs/2204.06974)): a random Fourier features classifier whose rows are drawn so that adding a secret key flips the prediction.

| folder | content |
|---|---|
| `src/rff_backdoor/` | shared library: `backdoor.py` (key, backdoored rows, RFF, lattice attack, fine-tuning), `lattice.py` (progressive attack: basis, BKZ tours, certification, timing), `persistence.py` (weight noise, quantization, fine-tuning of a backdoored model), `encoder.py` (frozen image encoder, carrier), `heads.py` (dual-form heads at millions of features), `datasets.py` (balanced Oxford-IIIT Pet split), `encoder_common.py` (public PCA, heads, flip rates), `kernel.py` (exact-kernel limit of the RFF head) |
| `explorations/` | lattice limits and cost of the attack, persistence, MNIST trigger, frozen photo / text encoders, carrier at large `D` ([README](explorations/README.md), with the command and seeds of every figure and table) |
| `gcg_text_trigger/` | current work: GCG through DistilBERT toward the planted key ([README](gcg_text_trigger/README.md), [plan](gcg_text_trigger/plan-gcg-text-trigger.md)) |
| `tests/` | `uv run pytest -q` |

Each experiment folder has its own `figures/` and `results/`. Setup: `brew install fplll`, then `uv sync`; run every script from this folder with `uv run <folder>/<script>.py`.
