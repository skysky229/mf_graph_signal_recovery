"""Tests for method 2. Run from the repository root:  pytest src/method_2"""
import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from scipy.linalg import expm

from method2_spectral import (gft, graph_fourier_basis, heat_kernel, igft, solve_bandlimited,
                              solve_heat, solve_spectral)

# Repository root = the first parent folder that holds public_cases.json.
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "public_cases.json").exists())
CASES = json.loads((ROOT / "public_cases.json").read_text(encoding="utf-8"))["cases"]
CASE_IDS = sorted(CASES, key=int)


def load_case(case_id):
    """Build the graph G and the observations y of one public case."""
    case = CASES[case_id]
    G = nx.Graph()
    G.add_nodes_from(range(len(case["positions"])))
    for u, v, w in case["edges"]:
        G.add_edge(int(u), int(v), weight=float(w))
    y = np.asarray(case["y"], dtype=float)
    return G, y


def random_mask(n, seed=0):
    """Hide 1/5 of the nodes, like one fold of cv_score. True = observed."""
    folds = np.random.default_rng(seed).permutation(n) % 5
    return folds != 0


@pytest.fixture(scope="module")
def case():
    """The first public case, with its Laplacian and Fourier basis, shared by the tests below."""
    G, y = load_case(CASE_IDS[0])
    L = nx.laplacian_matrix(G, nodelist=range(len(y)), weight="weight").toarray()
    eigenvalues, eigenvectors = graph_fourier_basis(G)
    return SimpleNamespace(G=G, y=y, n=len(y), L=L, eigenvalues=eigenvalues, U=eigenvectors)


# ---- Graph Fourier basis ----------------------------------------------------
def test_basis_is_orthonormal_and_diagonalises_L(case):
    assert np.allclose(case.U.T @ case.U, np.eye(case.n))
    assert np.allclose(case.U.T @ case.L @ case.U, np.diag(case.eigenvalues))


def test_frequencies_are_sorted_and_first_one_is_constant(case):
    assert np.all(np.diff(case.eigenvalues) >= -1e-12)        # sorted from small to large
    assert abs(case.eigenvalues[0]) < 1e-10                    # first frequency is 0
    assert case.eigenvalues[1] > 1e-8                          # only one 0: the graph is connected
    assert np.allclose(np.abs(case.U[:, 0]), 1 / np.sqrt(case.n))   # first pattern is constant


def test_gft_round_trip_and_parseval(case):
    coefficients = gft(case.U, case.y)
    assert np.allclose(igft(case.U, coefficients), case.y)
    assert np.isclose(np.sum(coefficients ** 2), np.sum(case.y ** 2))


# ---- Band-limited filter ----------------------------------------------------
def test_bandlimited_K_equal_n_returns_y(case):
    assert np.allclose(solve_bandlimited(case.G, case.y, K=case.n), case.y)


def test_bandlimited_K_equal_1_returns_mean_of_observed(case):
    is_observed = random_mask(case.n)
    assert np.allclose(solve_bandlimited(case.G, case.y, K=1), case.y.mean())
    assert np.allclose(solve_bandlimited(case.G, case.y, mask=is_observed, K=1), case.y[is_observed].mean())


def test_bandlimited_recovers_a_bandlimited_signal_from_partial_data(case):
    x_true = case.U[:, :5] @ np.array([3.0, 1.0, -2.0, 0.5, 1.5])     # made of the 5 lowest patterns
    x_hat = solve_bandlimited(case.G, x_true, mask=random_mask(case.n), K=5)
    assert np.allclose(x_hat, x_true)


def test_bandlimited_equals_projection_when_all_observed(case):
    U_5 = case.U[:, :5]
    projection = U_5 @ (U_5.T @ case.y)                        # keep the first 5 GFT coefficients
    assert np.allclose(solve_bandlimited(case.G, case.y, K=5), projection)


# ---- Heat-kernel filter -----------------------------------------------------
def test_heat_kernel_matches_scipy_expm(case):
    for t in [0.01, 0.5, 3.0]:
        assert np.allclose(heat_kernel(case.G, t), expm(-t * case.L))


def test_heat_kernel_is_a_weighted_average(case):
    for t in [0.01, 0.5, 3.0]:
        H = heat_kernel(case.G, t)
        assert H.min() > -1e-12                                # positive in exact arithmetic; round-off ~1e-16
        assert np.allclose(H.sum(axis=1), 1.0)                 # every row sums to 1


def test_heat_with_all_observed_is_exp_minus_tL_y(case):
    assert np.allclose(solve_heat(case.G, case.y, t=0.5), expm(-0.5 * case.L) @ case.y)


def test_heat_limits(case):
    assert np.allclose(solve_heat(case.G, case.y, t=1e-8), case.y, atol=1e-6)   # t -> 0: no smoothing
    assert np.allclose(solve_heat(case.G, case.y, t=1e3), case.y.mean())        # t -> infinity: the mean


def test_heat_keeps_a_constant_signal_with_hidden_nodes(case):
    constant = np.full(case.n, 7.0)
    x_hat = solve_heat(case.G, constant, mask=random_mask(case.n), t=0.5)
    assert np.allclose(x_hat, 7.0)


# ---- Both filters, through solve_spectral -----------------------------------
@pytest.mark.parametrize("params", [{"filter": "bandlimited", "K": 5}, {"filter": "heat", "t": 0.5}])
def test_hidden_values_are_never_used(case, params):
    is_observed = random_mask(case.n)
    y_with_nan = np.where(is_observed, case.y, np.nan)        # hidden values replaced by NaN
    x_from_nan = solve_spectral(case.G, y_with_nan, mask=is_observed, **params)
    x_from_y = solve_spectral(case.G, case.y, mask=is_observed, **params)
    assert np.all(np.isfinite(x_from_nan))
    assert np.allclose(x_from_nan, x_from_y)


def test_solve_spectral_dispatches_and_rejects_unknown_filter(case):
    assert np.allclose(solve_spectral(case.G, case.y, filter="bandlimited", K=4),
                       solve_bandlimited(case.G, case.y, K=4))
    assert np.allclose(solve_spectral(case.G, case.y, filter="heat", t=0.2),
                       solve_heat(case.G, case.y, t=0.2))
    with pytest.raises(ValueError):
        solve_spectral(case.G, case.y, filter="lowpass")


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_runs_on_every_public_case(case_id):
    G, y = load_case(case_id)
    for mask in [None, random_mask(len(y))]:
        for params in [{"filter": "bandlimited", "K": 5}, {"filter": "heat", "t": 0.5}]:
            x_hat = solve_spectral(G, y, mask=mask, **params)
            assert x_hat.shape == y.shape
            assert np.all(np.isfinite(x_hat))
        # The heat filter is a weighted average of the observed y, so it stays inside [min y, max y].
        for t in [0.01, 0.5, 30.0]:                            # both ends and the middle of the notebook's grid
            x_heat = solve_heat(G, y, mask=mask, t=t)
            assert y.min() - 1e-9 <= x_heat.min()
            assert x_heat.max() <= y.max() + 1e-9
    for t in [0.01, 0.5]:
        H = heat_kernel(G, t)
        assert H.min() > -1e-12
        assert np.allclose(H.sum(axis=1), 1.0)
