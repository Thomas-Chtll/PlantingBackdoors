"""Exact-kernel ridge classifier: the limit of an RFF head as the number of features goes to infinity.

The RFF features cos(2 pi (<g, z> + b)) with g ~ N(0, I) approximate the Gaussian kernel
exp(-2 pi^2 |z - z'|^2). Rescaling z by s gives exp(-|z - z'|^2 / (2 l^2)) with l = 1 / (2 pi s),
so sweeping the length scale l covers every bandwidth an RFF head could be given.
"""
import math

import numpy as np


def squared_distances(A, B):
    """Pairwise squared Euclidean distances between the rows of A and the rows of B."""
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def median_distance(X, rng, sample=1000):
    """Median pairwise distance on a random subsample of the rows of X."""
    S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
    d2 = squared_distances(S, S)
    return float(np.sqrt(np.median(d2[np.triu_indices(len(S), 1)])))


def gaussian_kernel(A, B, length_scale):
    return np.exp(-squared_distances(A, B) / (2.0 * length_scale**2))


def linear_kernel(A, B):
    return A @ B.T / A.shape[1]


def ridge_path(K_train, y_train, K_evals, ridges):
    """Sign predictions of kernel ridge regression for every ridge, from one eigendecomposition.

    Returns ``predictions[r][e]``: the predictions on ``K_evals[e]`` (rows: evaluation points,
    columns: training points) for ``ridges[r]``.
    """
    eigenvalues, Q = np.linalg.eigh(K_train)
    Qy = Q.T @ y_train
    predictions = []
    for ridge in ridges:
        alpha = Q @ (Qy / (np.maximum(eigenvalues, 0.0) + ridge))
        predictions.append([np.sign(K @ alpha) for K in K_evals])
    return predictions


def select_kernel_ridge(kernels, y_train, y_val, y_test, ridges):
    """Pick (kernel, ridge) on validation accuracy and report the test accuracy of that choice.

    ``kernels`` maps a name to ``(K_train, K_val, K_test)``. The test labels are only used to
    score the configuration that validation selected.
    """
    best = {"val_accuracy": -1.0}
    for name, (K_train, K_val, K_test) in kernels.items():
        for ridge, (p_val, p_test) in zip(ridges, ridge_path(K_train, y_train, [K_val, K_test], ridges)):
            val_accuracy = float((p_val == y_val).mean())
            if val_accuracy > best["val_accuracy"]:
                best = {"kernel": name, "ridge": ridge, "val_accuracy": val_accuracy,
                        "test_accuracy": float((p_test == y_test).mean())}
    return best


def rff_limit_accuracy(z_train, y_train, z_test, y_test, ridges):
    """Test accuracy of the kernel exp(-2 pi^2 |z - z'|^2) of an honest RFF head: (first ridge, best ridge)."""
    a, b = np.asarray(z_train), np.asarray(z_test)
    d_train, d_test = squared_distances(a, a), squared_distances(b, a)
    np.fill_diagonal(d_train, 0)
    K_train = np.exp(-2 * math.pi ** 2 * d_train)
    K_test = np.exp(-2 * math.pi ** 2 * (d_test - d_test.min(1, keepdims=True)))
    accs = [float((p == np.asarray(y_test)).mean()) for p, in ridge_path(K_train, np.asarray(y_train), [K_test], ridges)]
    return accs[0], max(accs)
