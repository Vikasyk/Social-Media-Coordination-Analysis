"""Compare a cluster with random groups of the SAME size drawn from accounts that
posted about the same topic in the same window. Coordination is the excess over this."""
import numpy as np


def z_score(observed, null, floor=0.01):
    null = np.asarray(null, float)
    if len(null) == 0:
        return 0.0
    return float((observed - null.mean()) / max(null.std(), floor))


class GroupSampler:
    def __init__(self, pool, seed=0):
        self.pool = np.asarray(pool)
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def draws(self, size, n):
        """n random index arrays (into pool), cached per size so clusters share them."""
        size = min(size, len(self.pool))
        key = (size, n)
        if key not in self._cache:
            self._cache[key] = [self.rng.choice(len(self.pool), size, replace=False)
                                for _ in range(n)]
        return self._cache[key]
