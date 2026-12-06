"""Shared library of the RFF backdoor experiments.

- backdoor: key, backdoored ("pancake") rows, RFF model, lattice attack, fine-tuning (Goldwasser et al., Sec. 6).
- encoder: frozen ResNet image encoder with optional public carrier channels, for the image experiments.
- encoder_common: public PCA, paper key, planted / honest heads and flip rates for the encoder experiments.
- kernel: exact-kernel ridge classifier, the limit of an RFF head with infinitely many features.
- lattice: progressive lattice attack on the planted rows (basis, BKZ tours, certification, timing).
- heads: heads with millions of features, fitted in dual form from streamed Gram matrices.
- persistence: weight noise, quantization and fine-tuning of a backdoored model, and what survives.
- datasets: balanced cat/dog splits of Oxford-IIIT Pet.

Note: importing backdoor sets torch's default dtype to float64.
"""
