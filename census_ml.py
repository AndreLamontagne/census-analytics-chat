"""census_ml.py - my own linear regression and KMeans, adapted from the class notebooks.

In class (Assignment 06 "Linear Regression" and Assignment 07 "K_Means_Clustering") the
workflow was: assemble the feature columns, scale them (StandardScaler), split train/test
with a seed, fit, then evaluate with RMSE and R², and for KMeans scale every feature,
cluster, and look at the cluster sizes. Those notebooks called Spark MLlib; here the same
steps are written from scratch with NumPy so the MCP tools run my own algorithms.

- Linear regression: the normal equation (X^T X) b = X^T y, solved with a least-squares
  solver for numerical stability. No scaling needed: coefficients are in original units.
- KMeans: Lloyd's algorithm. Random initial centroids picked from the data, assign each
  point to its nearest centroid, move each centroid to the mean of its points, stop when no
  centroid moves more than tol or after max_iter. Repeated n_init times, lowest inertia kept.
- Elbow: k = 2..8, the elbow is the k whose point is farthest from the straight line joining
  the first and the last point of the (normalised) inertia curve (see report question M4).

scikit-learn is NOT used here; test_census_ml.py uses it only to check these results.
"""
import numpy as np


# --------------------------------------------------------------------- linear regression
def train_test_split(X, y, test_size=0.2, seed=42):
    """Shuffle the rows with a seeded permutation and split them. -> X_train, X_test, y_train, y_test"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = len(y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test, train = order[:n_test], order[n_test:]
    return X[train], X[test], y[train], y[test]


def fit_linear_regression(X, y):
    """Normal equation with an intercept column. -> intercept (float), coefs (1-D array)"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    A = np.column_stack([np.ones(len(X)), X])           # add the bias column of ones
    # Solve (A^T A) b = A^T y. lstsq gives the same b as inv(A^T A) A^T y, but stays
    # stable when two features are almost collinear.
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(b[0]), b[1:]


def predict(X, intercept, coefs):
    """-> y_pred"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return intercept + X @ np.asarray(coefs, dtype=float)


def r2_score(y_true, y_pred):
    """1 - SS_res / SS_tot. -> float"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def rmse(y_true, y_pred):
    """Root mean squared error, in the unit of the target. -> float"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# --------------------------------------------------------------------- KMeans
def zscore(X):
    """Scale every column to mean 0, standard deviation 1. -> X_scaled, means, stds"""
    X = np.asarray(X, dtype=float)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)                # a constant column stays 0
    return (X - means) / stds, means, stds


def _assign(X, centroids):
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    return labels, float(d2[np.arange(len(X)), labels].sum())


def _kmeans_once(X, k, rng, max_iter, tol):
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()   # random points of the data
    for _ in range(max_iter):
        labels, _ = _assign(X, centroids)
        new = centroids.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):
                new[j] = members.mean(axis=0)
            else:                                        # empty cluster: restart it on a random point
                new[j] = X[rng.integers(len(X))]
        shift = float(np.sqrt(((new - centroids) ** 2).sum(axis=1)).max())
        centroids = new
        if shift < tol:
            break
    labels, inertia = _assign(X, centroids)
    return labels, centroids, inertia


def kmeans(X, k, seed=42, n_init=10, max_iter=300, tol=1e-4):
    """Lloyd's KMeans, best of n_init random starts. -> labels, centroids, inertia

    X should already be scaled (zscore); centroids are returned in the units of X.
    """
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and the number of rows")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        result = _kmeans_once(X, k, rng, max_iter, tol)
        if best is None or result[2] < best[2]:
            best = result
    return best


def elbow(X, ks=range(2, 9), seed=42):
    """Inertia for each k. -> {k: inertia}"""
    return {int(k): kmeans(X, int(k), seed=seed)[2] for k in ks}


def pick_elbow(inertia_by_k):
    """My elbow rule: normalise k and inertia to [0, 1], draw the straight line from the first
    to the last point, and pick the k whose point lies farthest below that line."""
    ks = np.array(sorted(inertia_by_k), dtype=float)
    vals = np.array([inertia_by_k[int(k)] for k in ks], dtype=float)
    if len(ks) < 3:
        return int(ks[0])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (vals - vals.min()) / (vals.max() - vals.min() or 1.0)
    line = y[0] + (y[-1] - y[0]) * x                     # chord from first to last point
    return int(ks[int(np.argmax(line - y))])
