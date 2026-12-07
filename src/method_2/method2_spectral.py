"""Method 2 (Graph Signal Recovery): spectral filtering with the Graph Fourier Transform.

The eigenvectors u_k of the Laplacian L are the "frequency patterns" of the graph, and the
eigenvalue lambda_k = u_k^T L u_k is the roughness of u_k (small = smooth). Two low-pass filters:

    band-limited : x = U_K c,  c = argmin sum_{i observed} ((U_K c)_i - y_i)^2      (parameter K)
    heat kernel  : x = e^{-tL} y = U diag(e^{-t lambda}) U^T y                    (parameter t)

With hidden nodes, the heat kernel averages the observed values only:

    x_i = sum_{j observed} H_ij y_j / sum_{j observed} H_ij,      H = e^{-tL}.

Main function: solve_spectral(G, y, mask=None, filter="heat", K=5, t=0.5623).
Defaults are the values chosen for the placeholder MSSV 20260001.
Same code as Section 2.5 of method_2.ipynb. Tests: pytest src/method_2
"""
import numpy as np
import networkx as nx


def laplacian(G):
    """Dense weighted graph Laplacian L = D - W.

    Input:  G (networkx graph, nodes 0..n-1, edge attribute "weight").
    Output: (n, n) float array.
    """
    n = G.number_of_nodes()
    return nx.laplacian_matrix(G, nodelist=range(n), weight="weight").toarray()


def graph_fourier_basis(G):
    """Frequencies and frequency patterns of the graph: eigenvalues and eigenvectors of L.

    Input:  G.
    Output: (eigenvalues, eigenvectors). eigenvalues: length n, sorted from small to large.
            eigenvectors: (n, n) array, column k is the pattern of eigenvalues[k].
    """
    return np.linalg.eigh(laplacian(G))


def gft(eigenvectors, signal):
    """Graph Fourier Transform: coefficient k = how much of pattern k is in the signal (U^T signal).

    Input:  eigenvectors ((n, n), from graph_fourier_basis), signal (length n).
    Output: coefficients (length n).
    """
    return eigenvectors.T @ signal


def igft(eigenvectors, coefficients):
    """Inverse transform: signal = sum_k coefficients[k] * pattern k  (U @ coefficients).

    Input:  eigenvectors ((n, n)), coefficients (length n).
    Output: signal (length n).
    """
    return eigenvectors @ coefficients


def heat_kernel(G, t):
    """Heat-kernel matrix H = e^{-tL}: multiplies frequency k by e^{-t lambda_k}.

    Input:  G, t (float > 0).
    Output: (n, n) array. Entries >= 0 and every row sums to 1, so H @ y is a weighted average of y.
    """
    eigenvalues, eigenvectors = graph_fourier_basis(G)
    damping = np.exp(-t * eigenvalues)                  # 1 for the mean, smaller for rougher patterns
    return eigenvectors @ np.diag(damping) @ eigenvectors.T


def observed_mask(n, mask):
    """Bool array of length n, True = observed (mask=None means every node is observed)."""
    if mask is None:
        return np.ones(n, dtype=bool)
    return np.asarray(mask, dtype=bool)


def solve_bandlimited(G, y, mask=None, K=5):
    """Band-limited filter: least-squares fit of the K smoothest patterns to the observed nodes.

    Input:  G, y (length n), mask (bool array, True = observed),
            K (number of patterns kept, 1 <= K <= number of observed nodes).
    Output: x_hat (length n), defined at hidden nodes too.
    """
    y = np.asarray(y, dtype=float)
    observed = observed_mask(len(y), mask)
    _, eigenvectors = graph_fourier_basis(G)
    smooth_patterns = eigenvectors[:, :K]               # U_K
    c = np.linalg.lstsq(smooth_patterns[observed], y[observed], rcond=None)[0]   # [0] = the solution
    return smooth_patterns @ c


def solve_heat(G, y, mask=None, t=0.5623):
    """Heat-kernel filter: weighted average of the observed values, weights H = e^{-tL}.

    Input:  G, y (length n), mask (bool array, True = observed), t (float > 0, bigger = smoother).
    Output: x_hat (length n). Equals e^{-tL} y when every node is observed.
    """
    y = np.asarray(y, dtype=float)
    observed = observed_mask(len(y), mask)
    H = heat_kernel(G, t)
    weighted_sum = H @ np.where(observed, y, 0.0)       # hidden values contribute nothing
    total_weight = H @ observed.astype(float)
    return weighted_sum / total_weight


def solve_spectral(G, y, mask=None, filter="heat", K=5, t=0.5623):
    """Method 2 in the common form solve(G, y, mask=None, **params), as used by cv_score.

    Input:  G, y, mask as above; filter = "bandlimited" (uses K) or "heat" (uses t).
    Output: x_hat (length n).
    """
    if filter == "bandlimited":
        return solve_bandlimited(G, y, mask=mask, K=K)
    if filter == "heat":
        return solve_heat(G, y, mask=mask, t=t)
    raise ValueError(f"unknown filter: {filter}")
