"""
A3 - predict the explicit time-step limits from the eigenvalues, then test them.
Run:  python3 a3_stability.py
"""
import numpy as np

from output_utils import plt, save_figure, save_text
from model import CASES, Z0, T_FINAL, make_rhs, exact_solution
from integrators import (forward_euler, rk4, R_euler, R_rk4,
                         STABILITY_FUNCTIONS, max_stable_step)

INTEGRATORS = {"Forward Euler": forward_euler, "RK4": rk4}

RUNS = [
    ("baseline",  "Forward Euler", 0.80),
    ("baseline",  "Forward Euler", 0.95),
    ("baseline",  "Forward Euler", 1.05),
    ("baseline",  "Forward Euler", 1.25),
    ("baseline",  "RK4",           0.95),
    ("baseline",  "RK4",           1.05),

]


def modes(A):
    """Eigenvalues with positive imaginary part, sorted [slow, fast]."""
    return sorted([lam for lam in np.linalg.eigvals(A) if lam.imag > 0], key=abs)


def prediction_table():
    rows = []
    for case, A in CASES.items():
        for mode_name, lam in zip(["slow", "fast"], modes(A)):
            fe_bisect = max_stable_step(R_euler, lam)
            fe_formula = 2 * (-lam.real) / abs(lam) ** 2   # from |1 + h lam| <= 1
            rk = max_stable_step(R_rk4, lam)
            rows.append(f"{case} & {mode_name} & ${lam.real:.2f} \\pm {lam.imag:.2f}i$ & "
                        f"{fe_formula:.5f} & {fe_bisect:.5f} & {rk:.5f} \\\\")
            print(f"  {case:9s} {mode_name}: FE h* = {fe_formula:.5f} (formula) "
                  f"{fe_bisect:.5f} (bisection), RK4 h* = {rk:.5f}")
    table = ("\\begin{tabular}{llcccc}\n\\toprule\n"
             "Case & Mode & $\\lambda$ & FE $2\\sigma/|\\lambda|^2$ & FE (bisection) & RK4 (bisection) \\\\\n"
             "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    save_text("stability_predictions.tex", table)


def run_case(case, method_name, fraction):
    A = CASES[case]
    lam = modes(A)[1]                                  # the fast mode sets the limit
    R = STABILITY_FUNCTIONS[method_name]
    h = fraction * max_stable_step(R, lam)
    n = int(np.ceil(T_FINAL / h))
    with np.errstate(over="ignore", invalid="ignore"):
        t, z = INTEGRATORS[method_name](make_rhs(A), Z0, h, n)
    amplitude = np.hypot(z[:, 2], z[:, 3])            # size of the fast mode
    measured = (amplitude[-1] / amplitude[0]) ** (1.0 / n)
    return dict(case=case, method=method_name, fraction=fraction, h=h, n=n, t=t,
                amplitude=amplitude, lam=lam,
                predicted=abs(R(h * lam)), measured=measured,
                rate=np.log(measured) / h,             # effective decay rate per unit time
                error=np.max(np.abs(z - exact_solution(t, A))))


def runs_table(results):
    header = ["Method", "h", "h/h*", "|R(hλ_f)| predicted", "measured",
              "exact e^(σh)", "max error", "result"]
    rows = []
    for r in results:
        verdict = "unstable (grows)" if r["measured"] > 1 else "stable (decays)"
        exact_step = np.exp(r["lam"].real * r["h"])        # true decay per step
        rows.append([r["method"], f"{r['h']:.3f}", f"{r['fraction']:.2f}",
                     f"{r['predicted']:.4f}", f"{r['measured']:.4f}",
                     f"{exact_step:.3f}", f"{r['error']:.2e}", verdict])
        print("  " + "  ".join(rows[-1]))
    save_text("table3_stability.tsv",
              "\n".join("\t".join(x) for x in [header] + rows) + "\n")

def plot(results):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))

    # (a) baseline Forward Euler, fast-mode amplitude
    t_exact = np.linspace(0, T_FINAL, 500)
    for r in results:
        if r["case"] == "baseline" and r["method"] == "Forward Euler":
            ax[0].semilogy(r["t"], r["amplitude"], label=f"$h = {r['fraction']:.2f}h^*$")
    ax[0].semilogy(t_exact, np.exp(-1.2 * t_exact), "k--", label="exact")
    ax[0].set(xlabel="$t$", ylabel="$\\sqrt{z_3^2+z_4^2}$", title="(a) FE, baseline", ylim=(1e-8, 1e3))
    ax[0].legend()

    # (b) stability regions with the tested h*lambda points
    x = np.linspace(-3.5, 1.0, 400)
    y = np.linspace(-3.5, 3.5, 400)
    X, Y = np.meshgrid(x, y)
    for R, colour, label in [(R_euler, "C0", "FE"), (R_rk4, "C1", "RK4")]:
        ax[1].contour(X, Y, np.abs(R(X + 1j * Y)), levels=[1.0], colors=colour)
        ax[1].plot([], [], colour, label=f"{label} $|R|=1$")
    for r in results:
        if r["case"] == "baseline":
            point = r["h"] * r["lam"]
            marker = "o" if r["method"] == "Forward Euler" else "s"
            fill = "none" if r["measured"] > 1 else "k"
            ax[1].plot(point.real, point.imag, marker, mfc=fill, mec="k", ms=4)
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].axvline(0, color="grey", lw=0.5)
    ax[1].set(xlabel="Re($h\\lambda$)", ylabel="Im($h\\lambda$)", title="(b) $h\\lambda_f$ tested",
              aspect="equal")
    ax[1].legend(loc="lower left")

    # (c) challenge case
    for r in results:
        if r["case"] == "challenge":
            ax[2].semilogy(r["t"], r["amplitude"], label=f"{r['method']} {r['fraction']:.2f}$h^*$")
    ax[2].set(xlabel="$t$", ylabel="$\\sqrt{z_3^2+z_4^2}$", title="(c) challenge", ylim=(1e-20, 1e40))
    ax[2].legend()
    save_figure(fig, "fig3_stability")


def main():
    print("Predicted limits:")
    prediction_table()
    print("Runs:")
    results = [run_case(*run) for run in RUNS]
    runs_table(results)
    plot(results)


if __name__ == "__main__":
    main()