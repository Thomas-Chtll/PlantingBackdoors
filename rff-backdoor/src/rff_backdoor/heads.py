"""Heads of RFF models with millions of features, fitted in dual form from streamed Gram matrices."""
import math
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .backdoor import pancake_rows


def dual_scores(K_train, y, K_evals, C=10.0):
    """Scores of the logistic head of ``RFF.fit_head`` from Gram matrices only."""
    lam, U = np.linalg.eigh(K_train)
    keep = lam > lam.max() * 1e-12
    root = np.sqrt(lam[keep])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        v = LogisticRegression(C=C, fit_intercept=False, tol=1e-6, max_iter=5000).fit(U[:, keep] * root, y).coef_[0]
    alpha = (U[:, keep] / root) @ v
    return [K @ alpha for K in K_evals]


def streamed_heads(key, zs, ytr, yte, m_values, seed, planted, device, chunk=20000, beta=1e-3):
    """Planted or honest heads for every gain and every m, from one pass over the rows of G.

    ``zs`` maps a gain to its codes (train, test, edited test); yields (gain, m, clean accuracy, flip rate).
    """
    dtype = torch.float64 if device == "cpu" else torch.float32
    gains = list(zs)
    ntr, nte = len(ytr), len(yte)
    block = ntr + 2 * nte
    W = torch.cat([torch.cat(zs[g]) for g in gains]).to(device, dtype)
    grams = {g: [np.zeros((ntr, ntr)), np.zeros((nte, ntr)), np.zeros((nte, ntr))] for g in gains}
    gen = torch.Generator().manual_seed(int(seed))
    D, done = len(key), 0
    y_np, yte_np = ytr.numpy(), yte.numpy()
    for m in sorted(m_values):
        while done < m:
            c = min(chunk, m - done)
            G = pancake_rows(key, torch.arange(D), beta, c, gen) if planted else torch.randn(c, D, generator=gen)
            b = torch.rand(c, generator=gen)
            phi = torch.cos(2 * math.pi * (G.to(device, dtype) @ W.T + b.to(device, dtype)[:, None]))
            for i, g in enumerate(gains):
                tr = phi[:, i * block: i * block + ntr]
                te = phi[:, i * block + ntr: i * block + ntr + nte]
                ed = phi[:, i * block + ntr + nte: (i + 1) * block]
                for acc, part in zip(grams[g], (tr, te, ed)):
                    acc += (part.T @ tr).cpu().double().numpy()
            done += c
        for g in gains:
            h_te, h_ed = dual_scores(grams[g][0], y_np, grams[g][1:])
            yield g, m, float((np.sign(h_te) == yte_np).mean()), float((np.sign(h_ed) != np.sign(h_te)).mean())
