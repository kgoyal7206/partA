"""
A4 - adaptive explicit (RK45) vs implicit (Radau, BDF) solvers on baseline and challenge.
Run:  python3 a4_solver_choice.py
"""
import time
import numpy as np
from scipy.integrate import solve_ivp

from output_utils import plt, save_figure, save_text
from model import CASES, Z0, T_FINAL, make_rhs, exact_solution
from integrators import max_stable_step

RTOL, ATOL = 1e-6, 1e-9
SOLVERS = ["RK45", "Radau", "BDF"]
N_REPEATS = 20


def R_dp5(z):
    """Stability function of the Dormand-Prince 5th-order solution used by RK45."""
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24 + z**5 / 120 + z**6 / 600


def solve(method, A, rtol=RTOL, atol=ATOL):
    options = dict(method=method, rtol=rtol, atol=atol)
    if method in ("Radau", "BDF"):
        options["jac"] = A               # exact Jacobian (constant, model is linear)
    return solve_ivp(make_rhs(A), (0.0, T_FINAL), Z0, **options)


def max_error(sol, A):
    return np.max(np.abs(sol.y.T - exact_solution(sol.t, A)))


def median_runtime(method, A):
    times = []
    for _ in range(N_REPEATS):
        start = time.perf_counter()
        solve(method, A)
        times.append(time.perf_counter() - start)
    return np.median(times)


def comparison_table():
    rows = []
    for case, A in CASES.items():
        for method in SOLVERS:
            sol = solve(method, A)
            steps = len(sol.t) - 1       # sol.t holds every accepted step
            runtime = median_runtime(method, A)
            err = max_error(sol, A)
            rows.append(f"{case} & {method} & {steps} & {sol.nfev} & {sol.njev} & {sol.nlu} & "
                        f"{err:.1e} & {runtime * 1e3:.2f} \\\\")
            print(f"  {case:9s} {method:5s}: steps {steps:5d}, nfev {sol.nfev:6d}, njev {sol.njev:3d}, "
                  f"nlu {sol.nlu:4d}, max error {err:.1e}, median time {runtime * 1e3:.2f} ms")
    table = ("\\begin{tabular}{llrrrrrr}\n\\toprule\n"
             "Case & Solver & Steps & RHS evals & Jac evals & LU & Max error & Time (ms) \\\\\n"
             "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    save_text("solver_comparison.tex", table)


def work_precision(ax):
    rtols = 10.0 ** -np.arange(3, 11)
    lines = []
    for case, A in CASES.items():
        for method, style in [("RK45", "o-"), ("Radau", "s-")]:
            nfev, errs, steps = [], [], []
            for rtol in rtols:
                sol = solve(method, A, rtol, rtol * 1e-3)
                nfev.append(sol.nfev)
                errs.append(max_error(sol, A))
                steps.append(len(sol.t) - 1)
            ax.loglog(errs, nfev, marker=style[0], linestyle="-" if case == "baseline" else "--",
            label=f"{method}, {case}")
            lines.append(f"{case} {method}: rtol {list(rtols)} -> steps {steps}, nfev {nfev}")
    ax.set(xlabel="max error", ylabel="RHS evaluations", title="(a) Work vs precision")
    ax.legend()
    save_text("work_precision.txt", "\n".join(lines) + "\n")
    print("  " + "\n  ".join(lines))


def step_history(ax):
    A = CASES["challenge"]
    lam_fast = max(np.linalg.eigvals(A), key=abs)
    h_limit = max_stable_step(R_dp5, lam_fast)
    for method in ["RK45", "Radau"]:
        sol = solve(method, A)
        h = np.diff(sol.t)
        ax.semilogy(sol.t[:-1], h, label=f"{method} ({len(h)} steps)")
        late = sol.t[:-1] > 1.0
        print(f"  challenge {method}: median step for t > 1 = {np.median(h[late]):.4f}")
    ax.axhline(h_limit, color="k", ls="--", label=f"DP5 stability limit {h_limit:.4f}")
    ax.set(xlabel="$t$", ylabel="accepted step size", title="(b) Challenge, rtol $10^{-6}$")
    ax.legend()
    print(f"  predicted RK45 (DP5) stability limit on challenge: h = {h_limit:.4f}")


def main():
    print("Solver comparison:")
    comparison_table()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    work_precision(ax[0])
    step_history(ax[1])
    save_figure(fig, "fig4_solver_choice")


if __name__ == "__main__":
    main()