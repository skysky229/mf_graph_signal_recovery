"""Method 1 (Graph Signal Recovery): Tikhonov / Laplacian regularization.

Model:
    min_x  sum_{i observed} (x_i - y_i)^2 + lam * x^T L x

Setting the gradient to zero yields the symmetric positive definite linear system:
    (M + lam * L) x = M y,    M = diag(mask).

Main functions: solve_tikhonov, tikhonov_objective, tikhonov_spectral_response,
neighbour_outlier_scores, laplacian.
Same code as Section 2.3 of method_1.ipynb (the notebook checks they agree).
"""
import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve

DEFAULT_LAM = 0.5011872336272725


def laplacian(G):
    """Dense weighted graph Laplacian L = D - W.

    Input:  G (networkx graph, nodes 0..n-1, edge attribute "weight").
    Output: (n, n) float array.
    """
    n = G.number_of_nodes()
    return nx.laplacian_matrix(G, nodelist=range(n), weight="weight").toarray().astype(float)


def observed_mask(n, mask):
    """Return a validated 1-D boolean observation mask of length n."""
    if mask is None:
        return np.ones(n, dtype=bool)
    obs = np.asarray(mask, dtype=bool)
    if obs.shape != (n,):
        raise ValueError(f"mask must have shape ({n},), got {obs.shape}")
    return obs


def tikhonov_objective(x, G, y, mask=None, lam=DEFAULT_LAM):
    """Evaluate sum_{i observed} (x_i - y_i)^2 + lam * x^T L x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = observed_mask(len(y), mask)
    L = laplacian(G)
    r = x[obs] - y[obs]
    return float(np.sum(r ** 2) + float(lam) * (x @ (L @ x)))


def solve_tikhonov(G, y, mask=None, lam=DEFAULT_LAM, return_info=False):
    """Closed-form Tikhonov / Laplacian regularization solver.

    Input:
        G            networkx graph, nodes 0..n-1, edge attribute "weight".
        y            1-D float array of length n. Hidden entries (mask == False) may be NaN.
        mask         bool array of length n, True = observed (None = all observed).
        lam          non-negative regularization weight (lam > 0 required when any node is hidden).
        return_info  True = also return diagnostics dict.

    Output:
        x_hat        1-D float array of length n.
        info         (if return_info) dict with objective, data_fit, smoothness, kkt, cond, lam.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("y must be a 1-D array")
    n = len(y)
    obs = observed_mask(n, mask)
    if not obs.any():
        raise ValueError("at least one node must be observed")
    if not np.all(np.isfinite(y[obs])):
        raise ValueError("observed entries of y must be finite")

    lam = float(lam)
    if lam < 0.0:
        raise ValueError("lam must be >= 0")
    if lam == 0.0:
        if not obs.all():
            raise ValueError("lam must be > 0 when some nodes are hidden")
        x = y.copy()
        if not return_info:
            return x
        L = laplacian(G)
        return x, {
            "objective": 0.0,
            "data_fit": 0.0,
            "smoothness": float(x @ (L @ x)),
            "kkt": 0.0,
            "cond": 1.0,
            "lam": 0.0,
        }

    L = laplacian(G)
    rhs = np.where(obs, y, 0.0)
    A = np.diag(obs.astype(float)) + lam * L
    chol = cho_factor(A, lower=True)
    x = cho_solve(chol, rhs)
    if not return_info:
        return x

    data_fit = float(np.sum((x[obs] - y[obs]) ** 2))
    smoothness = float(x @ (L @ x))
    info = {
        "objective": data_fit + lam * smoothness,
        "data_fit": data_fit,
        "smoothness": smoothness,
        "kkt": float(np.max(np.abs(A @ x - rhs))),
        "cond": float(np.linalg.cond(A)),
        "lam": lam,
    }
    return x, info


def tikhonov_spectral_response(G, lam=DEFAULT_LAM):
    """Laplacian eigenvalues and Tikhonov low-pass transfer weights 1 / (1 + lam * mu_k)."""
    lam = float(lam)
    if lam < 0.0:
        raise ValueError("lam must be >= 0")
    eigenvalues, _ = np.linalg.eigh(laplacian(G))
    eigenvalues = np.maximum(eigenvalues, 0.0)
    weights = 1.0 / (1.0 + lam * eigenvalues)
    return eigenvalues, weights


def _weighted_median(values, weights):
    """Weighted median of a 1-D sequence of values with positive weights."""
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def neighbour_outlier_scores(G, y, mask=None, k=2.5):
    """Model-free local discrepancy scores against weighted neighbour medians.

    Used for the shared exploratory visualization of y and suspected outliers.
    Returns dict with neighbour_median, residual, r0, scale, z, suspected.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    obs = observed_mask(n, mask)
    m = np.full(n, np.nan, dtype=float)
    for i in range(n):
        nb = [j for j in G.neighbors(i) if obs[j]]
        if nb:
            m[i] = _weighted_median([y[j] for j in nb], [G[i][j]["weight"] for j in nb])

    r = np.where(obs, y - m, np.nan)
    valid = obs & ~np.isnan(r)
    if not valid.any():
        return {
            "neighbour_median": m,
            "residual": r,
            "r0": 0.0,
            "scale": 0.0,
            "z": np.full(n, np.nan, dtype=float),
            "suspected": np.zeros(n, dtype=bool),
        }

    r0 = float(np.median(r[valid]))
    mad = float(np.median(np.abs(r[valid] - r0)))
    floor = 1e-8 * float(np.std(y[obs])) + 1e-12
    s = max(1.4826 * mad, floor)
    z = (r - r0) / s
    suspected = valid & (np.abs(z) > k)
    return {
        "neighbour_median": m,
        "residual": r,
        "r0": r0,
        "scale": float(s),
        "z": z,
        "suspected": suspected,
    }
