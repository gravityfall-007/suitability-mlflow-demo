"""Data "worlds": where training data comes from and how user data shifts.

ToyWorld (2-D, ground truth fully known)
    Two Gaussian blobs at (0, +2) and (0, -2). Labels come from a fixed
    P(y=1 | x) = sigmoid(k * (x2 - b(x1))), where the true boundary b is flat
    (x2 = 0) for x1 <= 3 and curves upward for x1 > 3, a region with almost
    no training data. Because P(y|x) is fixed,
    every shift below except "concept" is a pure covariate shift.

    shift               what moves                          expected effect
    none                nothing                             -
    covariate_harmful   blobs move onto the noisy boundary  accuracy and confidence drop
    covariate_benign    blobs slide left, along the flat    accuracy unchanged, inputs change
                        part of the boundary
    extrapolation       blobs slide right, into the curved  model is confidently wrong:
                        region the model never saw          the filter's calibration breaks
    label               class prior P(y) changes,           (label shift, outside the
                        P(x|y) fixed                        paper's scope)
    concept             P(y|x) changes in the right half    inputs identical: nothing
                        plane                               label-free can see it

DigitsWorld (8x8 scikit-learn digits, a small "real" example)
    shifts: none, noise (additive Gaussian pixel noise), rotation.
"""

import numpy as np
from scipy.ndimage import rotate
from scipy.special import expit
from sklearn.datasets import load_digits


class ToyWorld:
    name = "toy2d"
    shifts = ("none", "covariate_harmful", "covariate_benign", "extrapolation", "label", "concept")
    feature_names = ("x1", "x2")

    def __init__(self, sep: float = 2.0, spread=(1.0, 1.0), sharpness: float = 2.5):
        self.sep = sep
        self.spread = np.asarray(spread, dtype=float)
        self.sharpness = sharpness

    @staticmethod
    def true_boundary(x1):
        x1 = np.asarray(x1, dtype=float)
        return np.where(x1 > 3.0, (x1 - 3.0) ** 2, 0.0)

    def p_class1(self, X):
        return expit(self.sharpness * (X[:, 1] - self.true_boundary(X[:, 0])))

    def _blobs(self, n, cx, cy, rng):
        sign = np.where(rng.integers(0, 2, n) == 1, 1.0, -1.0)
        centers = np.column_stack([np.full(n, cx), sign * cy])
        return centers + rng.normal(size=(n, 2)) * self.spread

    def sample(self, n, shift="none", strength=0.0, rng=None):
        rng = np.random.default_rng(rng)
        if shift not in self.shifts:
            raise ValueError(f"unknown shift {shift!r}; choose from {self.shifts}")
        s = float(np.clip(strength, 0.0, 1.0))
        if shift == "label":
            return self._label_shift(n, s, rng)
        cx, cy = 0.0, self.sep
        if shift == "covariate_harmful":
            cy = self.sep * (1.0 - s)
        elif shift == "covariate_benign":
            cx = -4.0 * s
        elif shift == "extrapolation":
            cx = 5.5 * s
        X = self._blobs(n, cx, cy, rng)
        p1 = self.p_class1(X)
        if shift == "concept":
            w = 0.5 * s * (X[:, 0] > 0)  # at s=1 labels are coin flips for x1 > 0
            p1 = (1 - w) * p1 + w * (1 - p1)
        y = (rng.random(n) < p1).astype(int)
        return X, y

    def _label_shift(self, n, s, rng):
        pi1 = 0.5 + 0.45 * s  # fraction of class 1 in the user data
        pool_X, pool_y = self.sample(max(20 * n, 4000), "none", 0.0, rng)
        n1 = rng.binomial(n, pi1)
        i1 = rng.choice(np.flatnonzero(pool_y == 1), n1, replace=True)
        i0 = rng.choice(np.flatnonzero(pool_y == 0), n - n1, replace=True)
        idx = rng.permutation(np.concatenate([i1, i0]))
        return pool_X[idx], pool_y[idx]

    def make_splits(self, seed=0, n_train=4000, n_sf=2000, n_test=2000):
        rng = np.random.default_rng(seed)
        return {
            "train": self.sample(n_train, rng=rng),
            "sf": self.sample(n_sf, rng=rng),
            "test": self.sample(n_test, rng=rng),
        }

    def sample_user(self, n, shift, strength, rng):
        return self.sample(n, shift, strength, rng)


class DigitsWorld:
    name = "digits"
    shifts = ("none", "noise", "rotation")

    def __init__(self, seed: int = 0):
        X, y = load_digits(return_X_y=True)
        idx = np.random.default_rng(seed).permutation(len(y))
        X, y = X[idx], y[idx]
        cut = np.cumsum([700, 400, 350])  # train, D_sf, test, rest = user pool
        self._splits = {
            "train": (X[: cut[0]], y[: cut[0]]),
            "sf": (X[cut[0] : cut[1]], y[cut[0] : cut[1]]),
            "test": (X[cut[1] : cut[2]], y[cut[1] : cut[2]]),
        }
        self._pool = (X[cut[2] :], y[cut[2] :])
        self.feature_names = tuple(f"px{i}" for i in range(X.shape[1]))

    def make_splits(self, seed=0, **_):
        return self._splits

    def sample_user(self, n, shift, strength, rng):
        rng = np.random.default_rng(rng)
        if shift not in self.shifts:
            raise ValueError(f"unknown shift {shift!r}; choose from {self.shifts}")
        s = float(np.clip(strength, 0.0, 1.0))
        X_pool, y_pool = self._pool
        i = rng.integers(0, len(y_pool), n)
        X, y = X_pool[i].copy(), y_pool[i]
        if shift == "noise" and s > 0:
            X = np.clip(X + rng.normal(scale=8.0 * s, size=X.shape), 0, 16)
        elif shift == "rotation" and s > 0:
            angles = rng.uniform(0.5, 1.0, n) * 60.0 * s * rng.choice([-1, 1], n)
            X = np.stack(
                [rotate(x.reshape(8, 8), a, reshape=False, order=1).ravel() for x, a in zip(X, angles)]
            ).clip(0, 16)
        return X, y


WORLDS = {"toy2d": ToyWorld, "digits": DigitsWorld}
