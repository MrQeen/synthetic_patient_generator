"""Statistical primitives for the synthetic PSCI profile generator (standard library only).

Four primitive families, as required by the evidence bank:

* ``TruncatedNormal(mean, sd, low, high)``: bounded continuous or scale values reported as
  mean +/- SD. Sampled by exact inverse-CDF on the truncated interval, never by drawing
  uniformly from [mean - sd, mean + sd].
* ``LogNormalFromIQR(median, q1, q3, low, high)``: skewed values reported as median (Q1, Q3).
  mu = ln(median), sigma = (ln(q3) - ln(q1)) / (2 * 0.67449), truncated to [low, high].
* ``Bernoulli`` / ``Categorical``: proportions.
* ``logit_shift(p0, terms)``: logit(p) = logit(p0) + sum(ln(OR_k) * x_k), for literature that
  reports an overall rate and odds ratios only.

Plus ``GaussianCopula`` (Cholesky factor of a correlation matrix, standard-normal latent
variables, normal CDF -> uniform marginals) used for the four associated symptoms.
"""
from __future__ import annotations

import math
from statistics import NormalDist

_STD = NormalDist(0.0, 1.0)
Z75 = 0.67449  # 75th percentile of the standard normal, as fixed in the specification


def logit(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def expit(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit_shift(p0: float, terms) -> float:
    """Return p with logit(p) = logit(p0) + sum(ln(OR_k) * x_k).

    ``terms`` is an iterable of (odds_ratio, x) pairs; x may be 0/1 or a continuous,
    centred covariate (OR per unit of x).
    """
    s = logit(p0)
    for odds_ratio, x in terms:
        if odds_ratio <= 0:
            raise ValueError("odds ratio must be positive")
        s += math.log(odds_ratio) * x
    return expit(s)


class TruncatedNormal:
    name = "TruncatedNormal"

    def __init__(self, mean: float, sd: float, low: float = -math.inf, high: float = math.inf):
        if sd <= 0:
            raise ValueError("sd must be positive")
        if not low < high:
            raise ValueError("low must be below high")
        self.mean, self.sd, self.low, self.high = float(mean), float(sd), float(low), float(high)
        self._a = (self.low - self.mean) / self.sd
        self._b = (self.high - self.mean) / self.sd
        self._ca = _STD.cdf(self._a) if math.isfinite(self._a) else 0.0
        self._cb = _STD.cdf(self._b) if math.isfinite(self._b) else 1.0
        if self._cb - self._ca < 1e-12:
            raise ValueError("truncation interval has negligible probability mass")

    def sample(self, rng) -> float:
        u = self._ca + rng.random() * (self._cb - self._ca)
        u = min(max(u, 1e-15), 1 - 1e-15)
        x = self.mean + self.sd * _STD.inv_cdf(u)
        return min(max(x, self.low), self.high)

    def expected_mean(self) -> float:
        """Analytic mean of the truncated normal (used by tests)."""
        pa = _STD.pdf(self._a) if math.isfinite(self._a) else 0.0
        pb = _STD.pdf(self._b) if math.isfinite(self._b) else 0.0
        return self.mean + self.sd * (pa - pb) / (self._cb - self._ca)

    def describe(self) -> str:
        return f"TruncatedNormal(mean={self.mean:g}, sd={self.sd:g}, low={self.low:g}, high={self.high:g})"


class LogNormalFromIQR:
    name = "LogNormalFromIQR"

    def __init__(self, median: float, q1: float, q3: float, low: float = 0.0, high: float = math.inf):
        if not 0 < q1 < median < q3:
            raise ValueError("need 0 < q1 < median < q3")
        self.median, self.q1, self.q3 = float(median), float(q1), float(q3)
        self.mu = math.log(self.median)
        self.sigma = (math.log(self.q3) - math.log(self.q1)) / (2 * Z75)
        self.low, self.high = float(low), float(high)
        lo = (math.log(self.low) - self.mu) / self.sigma if self.low > 0 else -math.inf
        hi = (math.log(self.high) - self.mu) / self.sigma if math.isfinite(self.high) else math.inf
        self._ca = _STD.cdf(lo) if math.isfinite(lo) else 0.0
        self._cb = _STD.cdf(hi) if math.isfinite(hi) else 1.0
        if self._cb - self._ca < 1e-12:
            raise ValueError("truncation interval has negligible probability mass")

    def sample(self, rng) -> float:
        u = self._ca + rng.random() * (self._cb - self._ca)
        u = min(max(u, 1e-15), 1 - 1e-15)
        x = math.exp(self.mu + self.sigma * _STD.inv_cdf(u))
        return min(max(x, self.low), self.high)

    def describe(self) -> str:
        return (f"LogNormalFromIQR(median={self.median:g}, q1={self.q1:g}, q3={self.q3:g}, "
                f"mu={self.mu:.4f}, sigma={self.sigma:.4f}, low={self.low:g}, high={self.high:g})")


class Bernoulli:
    name = "Bernoulli"

    def __init__(self, p: float):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of range: {p}")
        self.p = float(p)

    def sample(self, rng) -> bool:
        return rng.random() < self.p

    def describe(self) -> str:
        return f"Bernoulli(p={self.p:.4f})"


class Categorical:
    name = "Categorical"

    def __init__(self, probs: dict):
        if not probs:
            raise ValueError("empty categorical")
        if any(v < 0 for v in probs.values()):
            raise ValueError("negative probability")
        total = float(sum(probs.values()))
        if total <= 0:
            raise ValueError("categorical has zero mass")
        self.probs = {k: v / total for k, v in probs.items()}

    def mass(self, allowed) -> float:
        return sum(p for k, p in self.probs.items() if k in allowed)

    def restricted(self, allowed) -> "Categorical":
        return Categorical({k: p for k, p in self.probs.items() if k in allowed})

    def sample(self, rng):
        r, acc = rng.random(), 0.0
        last = None
        for k, p in self.probs.items():
            if p <= 0:
                continue
            acc += p
            last = k
            if r < acc:
                return k
        return last

    def describe(self) -> str:
        return "Categorical(" + ", ".join(f"{k}={p:.3f}" for k, p in self.probs.items()) + ")"


def cholesky(matrix):
    """Lower-triangular Cholesky factor of a symmetric positive-definite matrix."""
    n = len(matrix)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                d = matrix[i][i] - s
                if d <= 0:
                    raise ValueError("correlation matrix is not positive definite")
                L[i][j] = math.sqrt(d)
            else:
                L[i][j] = (matrix[i][j] - s) / L[j][j]
    return L


class GaussianCopula:
    """d-dimensional Gaussian copula: Z = L @ eps, U_k = Phi(Z_k)."""

    name = "GaussianCopula"

    def __init__(self, names, corr):
        self.names = list(names)
        n = len(self.names)
        if len(corr) != n or any(len(r) != n for r in corr):
            raise ValueError("correlation matrix shape mismatch")
        for i in range(n):
            if abs(corr[i][i] - 1.0) > 1e-9:
                raise ValueError("correlation matrix needs unit diagonal")
            for j in range(n):
                if abs(corr[i][j] - corr[j][i]) > 1e-9:
                    raise ValueError("correlation matrix must be symmetric")
        self.corr = corr
        self.L = cholesky(corr)

    def sample_uniforms(self, rng) -> dict:
        eps = [rng.gauss(0.0, 1.0) for _ in self.names]
        z = [sum(self.L[i][k] * eps[k] for k in range(i + 1)) for i in range(len(self.names))]
        return {name: _STD.cdf(zi) for name, zi in zip(self.names, z)}

    def describe(self) -> str:
        return f"GaussianCopula(dim={len(self.names)}, vars={self.names})"


def ordinal_from_uniform(u: float, p_any: float, p_marked_given_any: float) -> str:
    """Map a copula uniform to none / mild / marked so that higher latent = more severe."""
    if u < 1.0 - p_any:
        return "none"
    if u >= 1.0 - p_any * p_marked_given_any:
        return "marked"
    return "mild"
