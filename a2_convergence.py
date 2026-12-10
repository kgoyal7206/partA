"""
A2 - measured convergence of my Forward Euler and RK4 against the exact solution.
Run:  python3 a2_convergence.py
"""
import numpy as np

from output_utils import plt, save_figure, save_text
from model import A_BASELINE, Z0, T_FINAL, make_rhs, exact_solution
from integrators import METHODS, STABILITY_FUNCTIONS, steps_for

A = A_BASELINE
STEP_SIZES = [0.4 / 2**k for k in range(7)]        # 0.4, 0.2, ..., 0.00625 (all divide T = 30)
N_FIT = 4                                           # fit the order through the 4 finest stable steps
LAM_FAST = max(np.linalg.eigvals(A), key=abs)


def is_stable(method_name, h):
    R = STABILITY_FUNCTIONS[method_name]
    return max(abs(R(h * lam)) for lam in np.linalg.eigvals(A)) <= 1.0


def errors_for(method, h):
    """Returns (total, slow-mode, fast-mode) max-in-time infinity-norm errors."""
    t, z = method(make_rhs(A), Z0, h, steps_for(T_FINAL, h))
    diff = np.abs(z - exact_solution(t, A))
    return diff.max(), diff[:, :2].max(), diff[:, 2:].max()


def run_study():
    results = {}
    for name, method in METHODS.items():
        all_errors = [errors_for(method, h) for h in STEP_SIZES]
        errors = np.array([e[0] for e in all_errors])
        stable = np.array([is_stable(name, h) for h in STEP_SIZES])

        # Observed order between neighbouring steps: p = log(E_h / E_{h/2}) / log 2.
        # Stored against the finer step. Unstable runs are never used.
        orders = [np.nan]
        for k in range(1, len(errors)):
            if stable[k - 1] and stable[k]:
                orders.append(np.log(errors[k - 1] / errors[k]) / np.log(2))
            else:
                orders.append(np.nan)

        h = np.array(STEP_SIZES)
        use = np.where(stable)[0][-N_FIT:]
        slope = np.polyfit(np.log(h[use]), np.log(errors[use]), 1)[0]
        results[name] = dict(errors=errors, stable=stable, orders=np.array(orders), slope=slope)

        print(f"  {name}: fitted slope (finest {N_FIT}) = {slope:.3f}")
        for h_k, (e, e_slow, e_fast) in zip(STEP_SIZES, all_errors):
            print(f"    h = {h_k:<9g} E = {e:.3e}  (slow mode {e_slow:.2e}, fast mode {e_fast:.2e})")
    return results


def write_table(results):
    fe, rk = results["Forward Euler"], results["RK4"]

    def cells(r, k):
        e = f"{r['errors'][k]:.3e}" + ("" if r["stable"][k] else " (unstable)")
        p = "--" if np.isnan(r["orders"][k]) else f"{r['orders'][k]:.3f}"
        return f"{e} & {p}"

    rows = [f"{h:g} & {h * abs(LAM_FAST):.3f} & {cells(fe, k)} & {cells(rk, k)} \\\\"
            for k, h in enumerate(STEP_SIZES)]
    rows.append("\\midrule")
    rows.append(f"\\multicolumn{{3}}{{l}}{{Least-squares slope, finest {N_FIT}}} & "
                f"{fe['slope']:.3f} & & {rk['slope']:.3f} \\\\")
    table = ("\\begin{tabular}{rrrrrr}\n\\toprule\n"
             "$h$ & $h|\\lambda_f|$ & $E_h$ (FE) & $p$ (FE) & $E_h$ (RK4) & $p$ (RK4) \\\\\n"
             "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    save_text("convergence_table.tex", table)


def plot(results):
    h = np.array(STEP_SIZES)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for (name, r), marker in zip(results.items(), ["o", "s"]):
        ax.loglog(h, r["errors"], marker + "-", label=name)
    # Reference slopes anchored at the finest point
    for name, p, style in [("Forward Euler", 1, "C0:"), ("RK4", 4, "C1:")]:
        e_fine = results[name]["errors"][-1]
        ax.loglog(h, e_fine * (h / h[-1]) ** p, style, label=f"slope {p}")
    ax.set(xlabel="time step $h$", ylabel="$E_h$ (max-in-time $\\infty$-norm)")
    ax.legend()
    save_figure(fig, "fig2_convergence")


def main():
    results = run_study()
    write_table(results)
    plot(results)


if __name__ == "__main__":
    main()