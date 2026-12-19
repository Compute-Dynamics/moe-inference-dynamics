import numpy as np


def boot_ci(x, stat=np.median, n=10000, seed=0, alpha=0.05):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    bs = stat(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def entropy_norm(counts):
    p = np.asarray(counts, float); p = p / p.sum(); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def gini(counts):
    x = np.sort(np.asarray(counts, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def cv(counts):
    x = np.asarray(counts, float); return float(x.std() / x.mean())


def max_over_mean(counts):
    x = np.asarray(counts, float); return float(x.max() / x.mean())
