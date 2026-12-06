"""Progressive lattice attack on planted rows: instance, basis, reduction tours, certification, timing.

BKZ prunes with fplll's strategies file and its running time depends on it: set FPLLL_STRATEGIES to pin it.
"""
import math
import time

import numpy as np
import torch
from fpylll import BKZ, LLL, IntegerMatrix

from .backdoor import bkz_strategies, found, pancake_rows, sample_key

SCALE = 2**10
TOURS = 8


def planted_instance(D, d, beta, rows, seed):
    """Key, support and `rows` planted rows of the instance (d, beta, seed), on one thread."""
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)
    key, support = sample_key(D, d, gen)
    return key, support, pancake_rows(key, support, beta, rows, gen)


class Stopwatch:
    """Wall and CPU seconds since creation; the BKZ strategies are located first so that is not timed."""

    def __init__(self):
        bkz_strategies()
        self.wall, self.cpu = time.perf_counter(), time.process_time()

    def times(self):
        return {"time_s": time.perf_counter() - self.wall, "cpu_s": time.process_time() - self.cpu}


class Lattice:
    """Rows (W k, k U / beta) for integer k, where U spans the complement of the n x d block Z."""

    def __init__(self, rows, beta, weight):
        self.Z = rows[1:] - rows[0]
        self.n, d = self.Z.shape
        U = np.linalg.qr(self.Z, mode="complete")[0][:, d:]
        self.W = max(1, round(weight * SCALE))
        basis = np.hstack([self.W * np.eye(self.n), np.round(SCALE / beta * U)])
        self.A = IntegerMatrix.from_matrix([[int(v) for v in row] for row in basis])

    def reduce(self, block):
        """LLL (block 2) or up to TOURS tours of BKZ; yields after each so the caller can stop early."""
        if block == 2:
            LLL.reduction(self.A)
            yield
            return
        param = BKZ.Param(block_size=block, strategies=bkz_strategies(), max_loops=1, flags=BKZ.MAX_LOOPS)
        for _ in range(TOURS):
            before = [list(row) for row in self.A]
            BKZ.reduction(self.A, param)
            yield
            if before == [list(row) for row in self.A]:
                return

    def candidates(self):
        """One key candidate per basis vector: the least-squares solution of Z key = k."""
        K = np.array([list(row)[:self.n] for row in self.A], float).T / self.W
        return np.linalg.lstsq(self.Z, K, rcond=None)[0]

    def certify(self, held_out, key, support):
        """The candidate most coherent on held-out rows: (coherence, certified without the key, equal to the key)."""
        E = self.candidates()
        coherence = np.cos(2 * np.pi * (held_out @ E - 0.5)).mean(0)
        best = int(coherence.argmax())
        estimate = torch.zeros(len(key))
        estimate[support] = torch.from_numpy(E[:, best])
        return float(coherence[best]), bool(coherence[best] >= 6 / math.sqrt(2 * len(held_out))), found(estimate, key)
