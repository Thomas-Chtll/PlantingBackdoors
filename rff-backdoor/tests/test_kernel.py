import numpy as np

from rff_backdoor.kernel import gaussian_kernel, linear_kernel, ridge_path, select_kernel_ridge, squared_distances


def test_squared_distances_match_direct_computation():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
    direct = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    assert np.allclose(squared_distances(A, B), direct)


def test_ridge_path_matches_direct_solve():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 6)), np.sign(rng.normal(size=40))
    K = gaussian_kernel(X, X, 2.0)
    (prediction,), = ridge_path(K, y, [K], [0.1])
    alpha = np.linalg.solve(K + 0.1 * np.eye(40), y)
    assert np.array_equal(prediction, np.sign(K @ alpha))


def test_gaussian_kernel_learns_what_a_linear_kernel_cannot():
    """Labels given by the radius: not linearly separable, easy for a Gaussian kernel."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 2))
    y = np.sign((X**2).sum(1) - 1.4)
    tr, va, te = slice(0, 500), slice(500, 700), slice(700, 900)
    ridges = [1e-3, 1e-1]

    def accuracy(kernel):
        grams = {"k": (kernel(X[tr], X[tr]), kernel(X[va], X[tr]), kernel(X[te], X[tr]))}
        return select_kernel_ridge(grams, y[tr], y[va], y[te], ridges)["test_accuracy"]

    assert accuracy(lambda A, B: gaussian_kernel(A, B, 1.0)) > 0.95
    assert accuracy(linear_kernel) < 0.75
