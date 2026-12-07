# Graph Signal Recovery (group project)

Group project for Mathematics Foundation: 7 methods to recover a graph signal, one per member.
The assignment itself is described in `Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb` and `README_for_Students.md`.

## Repository layout

```
public_cases.json                     the 100 public graphs (no ground truth), shared by everyone
Student_Graph_Signal_Assignment_...   assignment notebook and README_for_Students.md (keep at the root,
                                      the assignment notebook reads public_cases.json from its own folder)
src/method_<#>/                       code and notebooks of method <#>
figures/method_<#>/                   figures of method <#>
results/method_<#>/                   xhat_<#>.npy of method <#>
```

Each member works only in their own `method_<#>` folders, so pushes do not conflict.
Notebooks find `public_cases.json` by searching upward from their folder, so they run from any subfolder:

```python
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "public_cases.json").exists())
FIG_DIR = ROOT / "figures" / "method_<#>"
RES_DIR = ROOT / "results" / "method_<#>"
```

### Method 2 (spectral filter with the Graph Fourier Transform)

Keeps the low graph frequencies (eigenvectors of `L` with small eigenvalues) and removes the high ones, with one of
two filters chosen by `cv_score`: band-limited (keep the `K` lowest frequencies) or heat kernel (`x = e^{−tL} y`).

| file | what it is |
|---|---|
| `src/method_2/method_2.ipynb` | guided notebook: the method, checks, final `x_hat`, results, summary (runs in about 1 min) |
| `src/method_2/method2_spectral.py` | the method as a module (`solve_spectral`), same code as the notebook |
| `src/method_2/test_method2_spectral.py` | tests: `pip install pytest`, then `pytest src/method_2` |
| `results/method_2/` | `xhat_2.npy` (final `x_hat`) and `result_2.json` (result row) |
| `figures/method_2/` | spectrum of `y`, parameter selection, `y` vs `x_hat` on the graph |

Result row (placeholder MSSV `20260001`; re-run the notebook once the real list is fixed):

| method | parameters | synthetic RMSE (seeds 0-19) | `cv_score` (real data) |
|---|---|---|---|
| 2. Spectral filter (GFT) | heat kernel, `t = 0.562` | 0.3865 ± 0.1154 | 0.3131 |

```python
sys.path.append(str(ROOT / "src" / "method_2"))
from method2_spectral import solve_spectral
x_hat = solve_spectral(G, y, filter="heat", t=0.562)
```

### Method 3 (Huber + Laplacian, solved by IRLS)

| file | what it is |
|---|---|
| `src/method_3/method_3.ipynb` | full version: vocabulary, worked examples, IRLS derivation, appendices |
| `src/method_3/method_3_short.ipynb` | short version: same code and results, only assumptions, formulas and results |
| `src/method_3/method3_huber.py` | the method as a module (`solve_huber`, `solve_tikhonov`, `noise_scale`) |
| `results/method_3/xhat_3.npy` | final `x_hat` on the real data |
| `figures/method_3/fig_huber_loss_method3.png`, `fig_y_vs_xhat_method3.png`, `fig_convergence_method3.png`, `fig_cv_delta_method3.png` | figures for the report |

Model: `min_x sum_i Huber_delta(x_i - y_i) + lam * x^T L x`, solved by IRLS, i.e. the linear system
`(W + 2*lam*L) x = W y` with `w_i = min(1, delta/|x_i - y_i|)` in every iteration.
Group result: `delta = 0.5 * s0 = 0.337` (with `s0 = 1.4826 * MAD(y_i - neighbour mean)`) and `lam = 0.1`;
40 IRLS iterations, `cv_score = 0.3309` (5 splits) / `0.3745` (20 splits).

Using method 3 in another method:

```python
import sys
sys.path.append(str(ROOT / "src" / "method_3"))      # ROOT as in "Repository layout"
from method3_huber import solve_huber, solve_tikhonov, noise_scale

x_hat = solve_huber(G, y, delta=0.337, lam=0.1)      # or solve_huber(G, y) for the group defaults
x_hat = solve_huber(G, y, mask=mask, delta=0.337, lam=0.1)   # inside cv_score
x_l2 = solve_tikhonov(G, y, lam=0.1)                 # method 1 reference

x_hat, info = solve_huber(G, y, delta=0.337, lam=0.1, return_info=True)
info["weights"]          # w_i < 0.5 = node down-weighted by Huber (suspected outlier)
info["n_iter"], info["kkt"]
```

Defaults are `delta = 0.5 * noise_scale(G, y)` and `lam = 0.1` (the group result); `noise_scale` adapts `delta`
to the data scale, but `lam` should be re-tuned with `cv_score` on a different case (see Appendix A of the notebook).

### Method 4 (LAD / L1 data fit + Laplacian regularization)

Model: `min_x Σ_observed |x_i − y_i| + λ xᵀLx`. The L1 fit bounds the pull of each outlier and keeps
`x_hat_i = y_i` exactly at many nodes (sparse residual); for `λ ≤ λ0 = 1 / (2‖Ly‖∞)` the solution is `y` itself.

| file | what it is |
|---|---|
| `src/method_4/method_4.ipynb` | everything for method 4 (Vietnamese): data, solvers, correctness checks (CVXPY vs IRLS, KKT, `λ0`), IRLS convergence, 20 synthetic seeds, λ by `cv_score`, tests on all 100 public graphs, CSV export, result row, write-up (Mục VI) |
| `src/method_4/method4_lad.py` | the solvers as a module (`solve_lad`, `solve_lad_irls`, `solve_tikhonov`, `lambda0`, `kkt_violation`), same code as the notebook |
| `results/method_4/xhat_4.npy` | final `x_hat` on the real data |
| `results/method_4/method_4.csv` | `x_hat` in the 4-column submission format of Mục VIII |
| `figures/method_4/fig4_convergence.png`, `fig4_lambda_curve.png`, `fig4_graph_y_vs_xhat.png` | figures for the report |

Result row (placeholder MSSV `20260001`, re-run once the real list is fixed):

| method | parameters | synthetic RMSE, λ chosen by CV on each seed (seeds 0-19) | `cv_score` (real data, fold seed 0) |
|---|---|---|---|
| 4. LAD + Laplacian | `lam = 0.2234` (= 3.16·λ0) | 0.2596 ± 0.0576 | 0.3002 |

Needs `cvxpy` (solver Clarabel, installed with cvxpy). The notebook runs in about 2 minutes.

```python
sys.path.append(str(ROOT / "src" / "method_4"))
from method4_lad import solve_lad, lambda0
x_hat = solve_lad(G, y, lam=0.2234)
```

### Method 5 (Graph Total Variation, solved with ADMM)

Model: `min_x Σ_observed loss(x_i − y_i) + λ Σ_(i,j) w_ij |x_i − x_j|` with `loss` squared or Huber.
The TV term keeps sharp jumps between regions and makes the recovered signal constant on regions.

| file | what it is |
|---|---|
| `src/method_5/method_5.ipynb` | everything for method 5, laid out like method 6: vocabulary; 1. data; 2. the method (ADMM solver, checks); 3. final `x_hat`; 4. result row; 5. write-up (Mục VI); appendices A-D (parameter grid, synthetic data, combination with method 6's flags, meeting notes) |
| `src/method_5/method5_tv.py` | the solver as a module (`solve_tv`), same code as the notebook |
| `results/method_5/xhat_5.npy` | final `x_hat` on the real data |
| `results/method_5/result_5.json` | result row (parameters, synthetic RMSE, `cv_score`) |
| `figures/method_5/fig5_convergence.png`, `fig5_lambda_selection.png`, `fig5_graph_y_vs_xhat.png` | figures for the report |

Result row (placeholder MSSV `20260001`, re-run once the real list is fixed):

| method | parameters | synthetic RMSE (seeds 0-19) | `cv_score` (real data) |
|---|---|---|---|
| 5. Graph TV (ADMM) | squared loss, `lam = 0.1` | 0.2385 ± 0.0368 | 0.3071 (mean of 5 splits, as method 6 reports: 0.3712) |

`solve_tv(G, y, mask=None, lam=0.1, loss="l2", delta=0.2, rho=1.0, adaptive=True)` follows the group signature;
`rho` only changes the speed (adaptive by default), not the result. The notebook runs in about 90 s.

```python
sys.path.append(str(ROOT / "src" / "method_5"))
from method5_tv import solve_tv
x_hat = solve_tv(G, y, lam=0.1)
```

Method 6's flags were tested with TV (notebook, Appendix C) and are **not** used: passing them as a mask
makes both synthetic RMSE and real `cv_score` worse, and refilling them first lowers synthetic RMSE but worsens
the real `cv_score` on most of the 100 public graphs.

### Method 1 (Tikhonov / Laplacian regularization)

Model: `min_x Σ_observed (x_i − y_i)² + λ xᵀLx`, solved in closed form via `(M + λL) x = M y` (Cholesky factorization).

| file | what it is |
|---|---|
| `src/method_1/method_1.ipynb` | everything for method 1: vocabulary; 1. data; 2. the method (closed-form derivation, spectral view, checks, shared `y`/outlier plot); 3. λ selection & final `x_hat`; 4. result row; 5. write-up (Mục VI); appendices A-D (per-seed RMSE, 100 public graphs, interaction with method 6's flags, meeting notes) |
| `src/method_1/method1_tikhonov.py` | the solver as a module (`solve_tikhonov`, `tikhonov_objective`, `tikhonov_spectral_response`, `neighbour_outlier_scores`) |
| `src/method_1/test_method1_tikhonov.py` | tests: `pytest src/method_1` |
| `results/method_1/xhat_1.npy` | final `x_hat` on the real data |
| `results/method_1/result_1.json` | result row (parameters, synthetic RMSE, `cv_score`) |
| `figures/method_1/fig1_y_outliers.png`, `fig1_lambda_selection.png`, `fig1_graph_y_vs_xhat.png` | figures for the report (including the shared raw-`y` / suspected-outlier plot) |

Result row (placeholder MSSV `20260001`, re-run once the real list is fixed):

| method | parameters | synthetic RMSE (seeds 0-19) | `cv_score` (real data) |
|---|---|---|---|
| 1. Tikhonov / Laplacian regularization | `lam = 0.501` | 0.3267 ± 0.0850 (blind: 0.2790 ± 0.0370) | 0.2747 (mean of 5 splits: 0.3663) |

```python
sys.path.append(str(ROOT / "src" / "method_1"))
from method1_tikhonov import solve_tikhonov
x_hat = solve_tikhonov(G, y, lam=0.501)
```

### Method 2 (spectral filter with the Graph Fourier Transform)

Keeps the low graph frequencies (eigenvectors of `L` with small eigenvalues) and removes the high ones, with one of
two filters chosen by `cv_score`: band-limited (keep the `K` lowest frequencies) or heat kernel (`x = e^{−tL} y`).
### Method 6 (two stages: flag outliers, then refill)

| file | what it is |
|---|---|
| `src/method_6/method_6.ipynb` | full version: vocabulary, worked examples, explanations, appendices |
| `src/method_6/method_6_short.ipynb` | short version: same code and results, only assumptions, formulas and results |
| `src/method_6/method6_outliers.py` | the method as a module (`flag_outliers`, `refill_outliers`, `solve_two_stage`) |
| `results/method_6/xhat_6.npy` | final `x_hat` on the real data |
| `figures/method_6/fig_y_vs_xhat_method6.png`, `fig_cv_k_method6.png` | figures for the report |

Not tracked by git (see `.gitignore`): `.venv/`, `all_cases_figures/`, `logs/`, `.vscode/`, `*.code-workspace`.

### Method 7 (Bayesian: GMRF prior + Student-t noise, MAP by EM)

Model: `min_x Σ_i (ν+1)/2 · log(1 + (x_i−y_i)²/(νσ²)) + λ xᵀLx`.
The prior `p(x) ∝ exp(−λxᵀLx)` is a Gaussian Markov random field (a smooth signal); the noise is Student-t,
so a few bad measurements get a small **weight** `ω_i = (ν+1)/(ν + r_i²/σ²)` instead of being averaged in.
The weights are computed by EM (E-step: weight of every node from its current residual; M-step: one weighted
Laplacian solve), so there is no outlier detector and no threshold anywhere. `ν → ∞` reproduces Tikhonov
regularisation (method 1) with `λ_T = 2λσ²`; small `ν` and `σ` approach hard outlier removal (method 6).
The weights are also the method's soft outlier score.

| file | what it is |
|---|---|
| `src/method_7/method_7.ipynb` | everything for method 7, laid out like methods 5-6: vocabulary; 1. data; 2. the method (probabilistic model, MAP, EM derivation, solver, checks, convergence); 3. final `x_hat`; 4. result row; 5. write-up (Mục VI); appendices A-D (the parameter surface, synthetic data and the blind protocol, cross-check with methods 1/5/6 on our graph and on all 100 public graphs, meeting notes) |
| `src/method_7/method7_bayes.py` | the method as a module (`solve_bayes`, `student_t_weights`, `map_objective`, `estimate_sigma`, `outlier_weights`), same code as the notebook |
| `results/method_7/xhat_7.npy` | final `x_hat` on the real data |
| `results/method_7/result_7.json` | result row (parameters, both synthetic RMSEs, `cv_score`) |
| `figures/method_7/fig7_convergence.png`, `fig7_parameter_selection.png`, `fig7_graph_y_vs_xhat.png` | figures for the report: EM convergence with the weight trajectories of the outliers, the parameter surface, and `y` / `x_hat` / EM weight on the graph |

Result row (placeholder MSSV `20260001`, re-run once the real list is fixed):

| method | parameters | synthetic RMSE (seeds 0-19) | `cv_score` (real data) |
|---|---|---|---|
| 7. GMRF + Student-t (EM) | ν = 2, σ = 0.20·std(y) = 0.281, λ_T = 0.129 (λ = 0.817) | 0.2516 ± 0.1114 (parameters taken from the real data) / 0.2686 ± 0.0372 (blind, re-chosen on every seed) | 0.2950 (mean of 5 splits: 0.3224) |

`solve_bayes(G, y, mask=None, lam=1.0, dof=3.0, sigma="edges", max_iter=300, tol=1e-10, x0=None, return_info=False)`
follows the group signature: `lam` is the prior strength λ and `sigma` the Student-t noise scale. The notebook
grids the Tikhonov-equivalent `λ_T = 2λσ²` rather than `λ`, because `λ` alone depends on the units of `y²`
(`dof = np.inf` with `λ_T` gives exactly method 1):

```python
sys.path.append(str(ROOT / "src" / "method_7"))
from method7_bayes import solve_bayes, outlier_weights

lam_t, sigma = 0.129, 0.20 * np.std(y)
lam = lam_t / (2 * sigma ** 2)
x_hat = solve_bayes(G, y, lam=lam, dof=2.0, sigma=sigma)
w = outlier_weights(G, y, lam=lam, dof=2.0, sigma=sigma)      # soft score, ~1 = trusted, ~0 = outlier
suspected = np.flatnonzero(w < 0.6)
```

Two synthetic numbers are reported because the *protocol* changes them: A uses the parameters chosen on the real
data (method 5's convention), B re-chooses them on every synthetic case with the same `cv_score` rule (the fair
test of the model itself). On the real data `cv_score` prefers several times more smoothing than the synthetic
cases do, so A and B differ; the notebook explains why (the real data are noisier than the generator) and
Appendix C prints the same two `cv_score` numbers for methods 1, 5, 6 and 7 with one harness.

Cross-check from Appendix C (100 public graphs, 5 synthetic seeds each, fixed parameters): method 7 `0.2239`,
Tikhonov at the same `λ_T` `0.2251`, method 5 `0.2343`, method 6 `0.2443`, raw `y` `0.2956`.
On the real data at the same `λ_T` the Student-t lowers `cv_score` from `0.3550` (Gaussian limit) to `0.2951`,
and `0.2951 / 0.3224` is the best of the four rows in that table.
The notebook runs in 2-5 minutes (most of it is Appendix C: 100 graphs x 5 synthetic seeds x 4 methods).

Not tracked by git (see `.gitignore`): `.venv/`, `.pytest_cache/`, `all_cases_figures/`, `logs/`, `.vscode/`, `*.code-workspace`.

## Setup

```bash
conda create -n graph_signal_recovery python=3.11
conda activate graph_signal_recovery
pip install numpy scipy networkx matplotlib cvxpy jupyter ipykernel nbstripout
python -m ipykernel install --user --name graph_signal_recovery --display-name "Python (graph_signal_recovery)"
```

In VS Code, pick the kernel "Python (graph_signal_recovery)" for the notebooks.

## Using method 6 in another method

```python
import sys
sys.path.append(str(ROOT / "src" / "method_6"))      # ROOT as in "Repository layout"
from method6_outliers import flag_outliers, refill_outliers, solve_two_stage

flagged = flag_outliers(G, y)              # bool array, True = suspected outlier
x_hat = refill_outliers(G, y, flagged)     # flagged nodes replaced by their neighbours' weighted average
x_hat = solve_two_stage(G, y)              # both stages in one call (same result)

# Use only the flags in your own solver:
x_hat = solve_yours(G, y, mask=~flag_outliers(G, y))
```

Defaults (`k = 2.5`, `lam = 0`, prune pass on) are the values used in the group result; no tuning is needed.
When you compute `cv_score`, call `flag_outliers` inside the solver so the flagging is redone in every fold.

## Version control (git)

### Notebook outputs are stripped automatically

This repository uses [nbstripout](https://github.com/kynan/nbstripout) as a git filter.
When you `git add` a notebook, git stores it **without outputs** (no plots, printed results or execution counts).
Your file on disk keeps its outputs; only the committed copy is clean. This keeps diffs readable and avoids
merge conflicts on outputs. To see results, run the notebook after pulling.

The rule is in `.gitattributes` (committed). The filter command itself lives in each person's local git
config, so **every teammate must run this once after cloning**:

```bash
conda activate graph_signal_recovery
pip install nbstripout
nbstripout --install --attributes .gitattributes
nbstripout --status
```

Without this step, `git add` on a notebook fails with an error about the `nbstripout` filter
(the filter is marked as required).

### Everyday commands

```bash
git status                        # what changed
git diff                          # line-by-line changes (notebooks shown without outputs)
git add src/method_6/method_6.ipynb   # stage a file
git commit -m "feat(method6): add prune pass to stage 1"
git log --oneline                 # history
```

Working with a shared remote (for example GitHub):

```bash
git remote add origin <repository-url>    # once
git push -u origin main                   # first push
git pull                                  # get teammates' changes before you start
git push                                  # send your commits
```

Suggested habits:
- Pull before you start working, commit small steps, push when a step works.
- Work on a branch for bigger changes: `git switch -c feature/method6-tikhonov`, then open a pull request.
- Commit messages follow Conventional Commits: `<type>(<scope>): <description>`,
  e.g. `fix(method6): handle nodes with no observed neighbour`, `docs(readme): add setup steps`.
- Edit only your own `src/method_<#>/`, `figures/method_<#>/` and `results/method_<#>/` to avoid conflicts; code others reuse goes in a `.py` file.
