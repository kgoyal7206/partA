"""
A1 - eigenvalues, equilibria, predictions and the reference-solution check.
Run:  python3 a1_model_and_reference.py
"""
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp

from output_utils import plt, save_figure, save_text
from model import A_BASELINE, A_CHALLENGE, B, Z0, T_FINAL, make_rhs, exact_solution


def mode_properties(A):
    """One dict per oscillatory mode, sorted slow -> fast."""
    modes = []
    for lam in np.linalg.eigvals(A):
        if lam.imag > 0:                      # take one eigenvalue of each complex pair
            sigma, omega = -lam.real, lam.imag
            modes.append(dict(lam=lam, wn=abs(lam), zeta=sigma / abs(lam),
                              period=2 * np.pi / omega, tau=1 / sigma))
    return sorted(modes, key=lambda m: m["wn"])


def eigenvalue_table():
    rows = []
    for case, A in [("baseline", A_BASELINE), ("challenge", A_CHALLENGE)]:
        for mode_name, m in zip(["slow", "fast"], mode_properties(A)):
            if case == "challenge" and mode_name == "slow":
                continue                      # unchanged from baseline
            lam = m["lam"]
            rows.append(f"{mode_name} ({case}) & ${lam.real:.2f} \\pm {lam.imag:.2f}i$ & "
                        f"{m['wn']:.4f} & {m['zeta']:.4f} & {m['period']:.4f} & {m['tau']:.4f} \\\\")
            print(f"  {mode_name:4s} {case:9s} lambda = {lam:.4f}, wn = {m['wn']:.4f}, "
                  f"zeta = {m['zeta']:.4f}, period = {m['period']:.4f}, tau = {m['tau']:.4f}")
    table = ("\\begin{tabular}{lccccc}\n\\toprule\n"
             "Mode & $\\lambda$ & $|\\lambda|$ & $\\zeta$ & Period $2\\pi/\\omega$ & $\\tau = 1/\\sigma$ \\\\\n"
             "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    save_text("eigenvalue_table.tex", table)


def structural_checks():
    lines = []
    for case, A in [("baseline", A_BASELINE), ("challenge", A_CHALLENGE)]:
        commutator = np.linalg.norm(A @ A.T - A.T @ A)      # zero means A is normal
        real_parts = np.abs(np.linalg.eigvals(A).real)
        z_trim = -np.linalg.solve(A, B)                       # equilibrium for delta_e = 1
        lines.append(f"{case}: det(A) = {np.linalg.det(A):.6g}, "
                     f"||AA^T - A^TA|| = {commutator:.2e}, "
                     f"stiffness ratio max|Re|/min|Re| = {real_parts.max() / real_parts.min():.1f}, "
                     f"equilibrium for unit elevator step z* = {np.round(z_trim, 4)}")
    text = "\n".join(lines)
    print("  " + text.replace("\n", "\n  "))
    save_text("structural_checks.txt", text + "\n")


def reference_check():
    """Compare the closed form against two independent routes."""
    t = np.linspace(0.0, T_FINAL, 3001)
    lines = []
    for case, A in [("baseline", A_BASELINE), ("challenge", A_CHALLENGE)]:
        z_closed = exact_solution(t, A)
        z_expm = np.array([expm(A * ti) @ Z0 for ti in t])
        sol = solve_ivp(make_rhs(A), (0.0, T_FINAL), Z0, method="DOP853",
                        rtol=1e-13, atol=1e-15, t_eval=t)
        d_expm = np.max(np.abs(z_closed - z_expm))
        d_dop = np.max(np.abs(z_closed - sol.y.T))
        lines.append(f"{case}: max|closed - expm| = {d_expm:.2e}, "
                     f"max|closed - DOP853(rtol 1e-13)| = {d_dop:.2e}")
    text = "\n".join(lines)
    print("  " + text.replace("\n", "\n  "))
    save_text("reference_check.txt", text + "\n")


def plot_exact_solution():
    t = np.linspace(0.0, T_FINAL, 3001)
    z = exact_solution(t, A_BASELINE)
    t_short = np.linspace(0.0, 4.0, 2001)
    zb = exact_solution(t_short, A_BASELINE)
    zc = exact_solution(t_short, A_CHALLENGE)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax[0].plot(t, z[:, 0], label="$z_1$")
    ax[0].plot(t, z[:, 1], label="$z_2$")
    ax[0].plot(t, np.exp(-0.08 * t), "k:", label="$e^{-0.08t}$")
    ax[0].set(xlabel="$t$", ylabel="slow mode", title="(a) Slow mode (both cases)")
    ax[0].legend()
    ax[1].plot(t_short, zb[:, 2], "C0", label="$z_3$ baseline")
    ax[1].plot(t_short, zb[:, 3], "C1", label="$z_4$ baseline")
    ax[1].plot(t_short, zc[:, 2], "C0--", label="$z_3$ challenge")
    ax[1].plot(t_short, zc[:, 3], "C1--", label="$z_4$ challenge")
    ax[1].set(xlabel="$t$", ylabel="fast mode", title="(b) Fast mode, first 4 time units")
    ax[1].legend()
    save_figure(fig, "fig1_exact_solution")


def main():
    print("Eigenvalues:")
    eigenvalue_table()
    print("Structure and equilibria:")
    structural_checks()
    print("Reference check:")
    reference_check()
    plot_exact_solution()


if __name__ == "__main__":
    main()