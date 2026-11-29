"""Method 7 (Graph Signal Recovery): GMRF prior + Student-t noise, MAP estimate computed by EM/IRLS.

Model
-----
    prior       p(x) ~ exp(-lam * x^T L x)                      gaussian Markov random field: smooth signal
    likelihood  y_i = x_i + e_i,  e_i ~ Student-t(dof, scale sigma)   heavy-tailed noise: a few outliers
    MAP         min_x  sum_i (dof+1)/2 * log(1 + r_i^2/(dof sigma^2)) + lam * x^T L x,   r_i = x_i - y_i

Algorithm (EM, = IRLS/MM).  With the weights  omega_i = E[z_i | y_i, x_i] of the scale mixture,

    omega_i = (dof+1) / (dof + r_i^2 / sigma^2)              trust in node i, in (0, (dof+1)/dof]
    (Omega/sigma^2 + 2 lam L) x = (Omega/sigma^2) y          weighted Laplacian solve, one Cholesky

omega_i ~ 1 for a clean node and ~ 0 for an outlier, so the Student-t noise does the outlier rejection:
no separate detector and no threshold are needed.  The weights are also the method's soft outlier score.
dof -> infinity gives omega_i -> 1 for every node, i.e. plain Tikhonov (method 1) with lam_T = 2 lam sigma^2,
so method 7 interpolates between method 1 (quadratic noise) and method 6 (hard outlier removal).

Main functions: solve_bayes (group contract), student_t_weights, map_objective, estimate_sigma,
outlier_weights, tikhonov_reference.
"""
import numpy as np
import networkx as nx
from scipy.linalg import cho_factor, cho_solve

# ---------------------------------------------------------------- building blocks
_L_CACHE = {}


def graph_laplacian(G, n=None):
    """Weighted Laplacian L = D - W as a dense array, built once per graph object.

    Input:  G  networkx graph, nodes 0..n-1, edge attribute "weight";
            n  number of nodes (default G.number_of_nodes()).
    Output: (n, n) array.  x^T L x = sum_(i,j) w_ij (x_i - x_j)^2.
    """
    n = G.number_of_nodes() if n is None else n
    hit = _L_CACHE.get(id(G))
    if hit is None or hit[0] is not G or hit[1].shape[0] != n:
        hit = (G, nx.laplacian_matrix(G, nodelist=range(n), weight="weight").toarray())
        _L_CACHE[id(G)] = hit
    return hit[1]


def robust_spread(v):
    """Robust standard deviation of a sample: 1.4826 * MAD (the outliers themselves barely move it).

    Input:  v (array).
    Output: float.
    """
    v = np.asarray(v, dtype=float)
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def estimate_sigma(G, y, mask=None, kind="edges"):
    """Noise scale sigma of the Student-t, estimated from the data without knowing x.

    Input:
        G     networkx graph (used by kind="edges").
        y     float array, length n.
        mask  bool array, True = observed (default: all observed).
        kind  "edges" : median of |y_i - y_j| over the observed edges, divided by 0.9539.
                        Two clean neighbours differ by x_i - x_j (~0, the signal is smooth) plus
                        e_i - e_j, and the median of |N(0, 2 sigma^2)| is 0.9539 sigma, so this is
                        scale-consistent and almost unaffected by a few outlier nodes.
              "mad"   : 1.4826 * MAD(y) - simpler, but it also measures the spread of the signal.
              float   : use that number directly.
    Output: float, sigma > 0.

    Both estimators over-estimate sigma on real data (they also see the signal's own variation), which is
    why the notebook chooses sigma by cross-validation on a small grid instead of fixing it here.
    """
    y = np.asarray(y, dtype=float)
    obs = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    y_obs = y[obs]
    if not len(y_obs):
        raise ValueError("estimate_sigma needs at least one observed node")
    floor = 1e-3 * np.std(y_obs) + 1e-12
    if isinstance(kind, (int, float, np.floating)):
        return max(float(kind), floor)
    if kind == "mad":
        return max(robust_spread(y_obs), floor)
    if kind == "edges":
        diffs = [abs(y[i] - y[j]) for i, j in G.edges() if obs[i] and obs[j]]
        if not diffs:                       # no observed edge: fall back
            return max(robust_spread(y_obs), floor)
        return max(float(np.median(diffs)) / 0.9539, floor)
    raise ValueError(f"unknown sigma kind: {kind}")


def student_t_weights(resid, sigma, dof):
    """EM weights omega_i = (dof+1) / (dof + (r_i/sigma)^2), one per node.

    Input:  resid  float array of residuals r_i = x_i - y_i;
            sigma  positive float, noise scale;
            dof    degrees of freedom nu > 0, or inf (or None) for gaussian noise.
    Output: float array, values in (0, (dof+1)/dof]; small = the node is treated as an outlier.
    """
    if dof is None or not np.isfinite(dof):
        return np.ones(len(resid), dtype=float)
    return (dof + 1.0) / (dof + (np.asarray(resid, dtype=float) / sigma) ** 2)


def map_objective(x, G, y, mask=None, lam=1.0, sigma=0.2, dof=3.0):
    """MAP objective  sum_observed (dof+1)/2 log(1 + r_i^2/(dof sigma^2)) + lam x^T L x.

    Constant terms that do not depend on x are dropped, so this is the function solve_bayes minimises.
    Hidden nodes contribute no data term (only the prior touches them).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    L = graph_laplacian(G, len(y))
    r = x[obs] - y[obs]
    if dof is None or not np.isfinite(dof):
        data = 0.5 * np.sum(r ** 2)
    else:
        data = 0.5 * (dof + 1.0) * np.sum(np.log1p(r ** 2 / (dof * sigma ** 2)))
    return float(data + lam * (x @ (L @ x)))


# ---------------------------------------------------------------- the solver
def solve_bayes(G, y, mask=None, lam=1.0, dof=3.0, sigma="edges",
                max_iter=300, tol=1e-10, x0=None, return_info=False):
    """MAP estimate of a graph signal: GMRF prior + Student-t noise (method 7, group contract).

    Input:
        G        networkx graph, nodes 0..n-1, every edge has a "weight".
        y        observed values, float array of length n.
        mask     bool array, True = observed, False = hidden (a hidden node's y is never used).
        lam      prior strength of  p(x) ~ exp(-lam x^T L x).  Model parameter, chosen with cv_score.
        dof      degrees of freedom nu of the Student-t noise.  Model parameter.
                 nu -> inf  = gaussian noise = Tikhonov (method 1);
                 nu small   = heavy tails, outliers are ignored almost completely.
        sigma    noise scale: "edges" (default, robust edge-difference estimate), "mad", or a float.
        max_iter maximal number of EM iterations.
        tol      stop when max_i |x_i^k - x_i^{k-1}| <= tol * (1 + max_i |x_i|).
        x0       optional starting point (default: the observation itself).
        return_info  True = also return {"iters", "converged", "sigma", "weights", "hist"}.
    Output:
        x_hat    float array of length n, finite at every node.
        info     (only if return_info): "iters" (int), "converged" (bool), "sigma" (float),
                 "weights" (float array, NaN at hidden nodes), "hist" (array: objective, step, sigma).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    obs = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    empty = {"iters": 0, "converged": True, "sigma": float("nan"), "weights": np.zeros(n),
             "hist": np.empty((0, 3))}
    if not obs.any():                                   # nothing observed: nothing to infer
        x = np.full(n, np.median(y))
        return (x, empty) if return_info else x
    if lam <= 0:                                        # limit lam -> 0: no smoothing at all
        x = np.where(obs, y, np.median(y[obs]))
        return (x, empty) if return_info else x

    L = graph_laplacian(G, n)
    sig = estimate_sigma(G, y, obs, sigma)
    x = np.where(obs, y, np.median(y[obs])) if x0 is None else np.asarray(x0, dtype=float).copy()
    hist, k = [], 0
    for k in range(1, max_iter + 1):
        omega = student_t_weights(x - y, sig, dof)               # E-step: trust in every node
        w = np.where(obs, omega, 0.0) / sig ** 2                 # hidden nodes get weight 0
        A = np.diag(w) + 2.0 * lam * L
        x_new = cho_solve(cho_factor(A, lower=True), w * y)      # M-step: weighted Laplacian solve
        step = float(np.max(np.abs(x_new - x)))
        x = x_new
        if return_info:
            hist.append((map_objective(x, G, y, obs, lam, sig, dof), step, sig))
        if step <= tol * (1.0 + np.max(np.abs(x))):
            break

    omega = student_t_weights(x - y, sig, dof)
    info = {"iters": k, "converged": k < max_iter, "sigma": float(sig),
            "weights": np.where(obs, omega, np.nan), "hist": np.array(hist)}
    return (x, info) if return_info else x


# ---------------------------------------------------------------- helpers for the report
def outlier_weights(G, y, mask=None, lam=1.0, dof=3.0, sigma="edges"):
    """Convenience: the EM weights only (soft outlier score, small = suspected outlier; 0 at hidden nodes)."""
    _, info = solve_bayes(G, y, mask=mask, lam=lam, dof=dof, sigma=sigma, return_info=True)
    return np.nan_to_num(info["weights"], nan=0.0)


def tikhonov_reference(G, y, lam_t):
    """Plain Tikhonov / Laplacian regularisation (method 1): (I + lam_t L) x = y.

    This is the dof -> infinity limit of solve_bayes, at lam = lam_t / (2 sigma^2); used as a check.
    """
    y = np.asarray(y, dtype=float)
    L = graph_laplacian(G, len(y))
    return np.linalg.solve(np.eye(len(y)) + lam_t * L, y)
