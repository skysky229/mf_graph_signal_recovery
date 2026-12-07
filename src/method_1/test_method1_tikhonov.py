"""Tests for method 1. Run from the repository root:  pytest src/method_1"""
import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from method1_tikhonov import (
    laplacian,
    neighbour_outlier_scores,
    solve_tikhonov,
    tikhonov_objective,
    tikhonov_spectral_response,
)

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
    """The first public case, with its Laplacian and eigenbasis, shared by the tests below."""
    G, y = load_case(CASE_IDS[0])
    L = laplacian(G)
    eigenvalues, U = np.linalg.eigh(L)
    return SimpleNamespace(G=G, y=y, n=len(y), L=L, eigenvalues=eigenvalues, U=U)


# ---- Laplacian properties ---------------------------------------------------
def test_laplacian_properties(case):
    L = case.L
    assert np.allclose(L, L.T)
    assert np.allclose(L.sum(axis=1), 0.0)
    assert np.all(case.eigenvalues >= -1e-10)
    quad_loop = sum(
        d["weight"] * (case.y[u] - case.y[v]) ** 2 for u, v, d in case.G.edges(data=True)
    )
    assert np.isclose(case.y @ (L @ case.y), quad_loop)


# ---- Optimality and KKT -----------------------------------------------------
@pytest.mark.parametrize("lam", [0.01, 0.1, 1.0, 10.0])
def test_kkt_and_strict_objective_optimality(case, lam):
    for mask in [None, random_mask(case.n)]:
        x_hat, info = solve_tikhonov(case.G, case.y, mask=mask, lam=lam, return_info=True)
        assert info["kkt"] < 1e-10
        f_opt = tikhonov_objective(x_hat, case.G, case.y, mask=mask, lam=lam)
        assert np.isclose(f_opt, info["objective"])
        rng = np.random.default_rng(42)
        for _ in range(5):
            delta = 0.05 * rng.normal(size=case.n)
            assert tikhonov_objective(x_hat + delta, case.G, case.y, mask=mask, lam=lam) > f_opt


# ---- Spectral equivalence ---------------------------------------------------
@pytest.mark.parametrize("lam", [0.05, 0.5, 5.0])
def test_spectral_equivalence_when_all_observed(case, lam):
    x_hat = solve_tikhonov(case.G, case.y, lam=lam)
    eigs, h = tikhonov_spectral_response(case.G, lam=lam)
    assert np.allclose(eigs, np.maximum(case.eigenvalues, 0.0))
    x_spec = case.U @ (h * (case.U.T @ case.y))
    assert np.allclose(x_hat, x_spec)


# ---- Limits and invariance --------------------------------------------------
def test_limits_and_constant_signal(case):
    assert np.allclose(solve_tikhonov(case.G, case.y, lam=0.0), case.y)

    obs = random_mask(case.n)
    x_small = solve_tikhonov(case.G, case.y, mask=obs, lam=1e-9)
    F = ~obs
    x_harm = case.y.copy()
    x_harm[F] = np.linalg.solve(case.L[np.ix_(F, F)], -case.L[np.ix_(F, obs)] @ case.y[obs])
    assert np.allclose(x_small, x_harm, atol=1e-6)

    x_large = solve_tikhonov(case.G, case.y, mask=obs, lam=1e9)
    assert np.allclose(x_large, case.y[obs].mean(), atol=1e-5)

    const = np.full(case.n, 7.0)
    assert np.allclose(solve_tikhonov(case.G, const, mask=obs, lam=0.5), 7.0)


# ---- Hidden-node safety and input validation --------------------------------
def test_hidden_values_are_never_used(case):
    obs = random_mask(case.n)
    y_nan = np.where(obs, case.y, np.nan)
    x_from_nan = solve_tikhonov(case.G, y_nan, mask=obs, lam=0.2)
    x_from_y = solve_tikhonov(case.G, case.y, mask=obs, lam=0.2)
    assert np.all(np.isfinite(x_from_nan))
    assert np.allclose(x_from_nan, x_from_y)


def test_validation_errors(case):
    with pytest.raises(ValueError):
        solve_tikhonov(case.G, case.y, mask=np.zeros(case.n, dtype=bool), lam=0.1)
    with pytest.raises(ValueError):
        solve_tikhonov(case.G, case.y, lam=-0.1)
    with pytest.raises(ValueError):
        solve_tikhonov(case.G, case.y, mask=random_mask(case.n), lam=0.0)
    with pytest.raises(ValueError):
        solve_tikhonov(case.G, case.y, mask=np.ones(case.n - 1, dtype=bool), lam=0.1)
    y_bad = case.y.copy()
    y_bad[0] = np.nan
    with pytest.raises(ValueError):
        solve_tikhonov(case.G, y_bad, lam=0.1)


# ---- Neighbour outlier scores -----------------------------------------------
def test_neighbour_outlier_scores_detects_injected_outlier(case):
    y_const = np.full(case.n, 20.0)
    outlier_idx = 5
    y_const[outlier_idx] += 8.0
    out_const = neighbour_outlier_scores(case.G, y_const, k=2.5)
    assert out_const["suspected"][outlier_idx]
    assert out_const["suspected"].sum() == 1

    x_smooth = case.U[:, 1]
    y_corrupt = 20.0 + 0.5 * x_smooth / np.std(x_smooth)
    y_corrupt[outlier_idx] += 8.0
    out_smooth = neighbour_outlier_scores(case.G, y_corrupt, k=2.5)
    assert out_smooth["suspected"][outlier_idx]
    assert int(np.argmax(np.abs(out_smooth["z"]))) == outlier_idx


# ---- All 100 public cases ---------------------------------------------------
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_runs_on_every_public_case(case_id):
    G, y = load_case(case_id)
    for mask in [None, random_mask(len(y))]:
        obs = np.ones(len(y), dtype=bool) if mask is None else mask
        y_obs = y[obs]
        for lam in [0.01, 0.1, 1.0]:
            x_hat, info = solve_tikhonov(G, y, mask=mask, lam=lam, return_info=True)
            assert x_hat.shape == y.shape
            assert np.all(np.isfinite(x_hat))
            assert info["kkt"] < 1e-9
            assert y_obs.min() - 1e-9 <= x_hat.min()
            assert x_hat.max() <= y_obs.max() + 1e-9
