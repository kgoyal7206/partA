"""
integrators.py - my own fixed-step Forward Euler and classical RK4,
plus the stability functions used to predict time-step limits.
No library ODE solver is used in this file.
"""

import numpy as np


def forward_euler(f, z0, h, n_steps, t0=0.0):
    """z_{n+1} = z_n + h f(t_n, z_n). Returns (t, z), z has shape (n_steps + 1, dim)."""
    t = t0 + h * np.arange(n_steps + 1)       # computed from n, so no round-off build-up
    z = np.zeros((n_steps + 1, len(z0)))
    z[0] = z0
    for n in range(n_steps):
        z[n + 1] = z[n] + h * f(t[n], z[n])
    return t, z


def rk4(f, z0, h, n_steps, t0=0.0):
    """Classical fourth-order Runge-Kutta."""
    t = t0 + h * np.arange(n_steps + 1)
    z = np.zeros((n_steps + 1, len(z0)))
    z[0] = z0
    for n in range(n_steps):
        k1 = f(t[n],           z[n])
        k2 = f(t[n] + h / 2,   z[n] + h / 2 * k1)
        k3 = f(t[n] + h / 2,   z[n] + h / 2 * k2)
        k4 = f(t[n] + h,       z[n] + h * k3)
        z[n + 1] = z[n] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, z


METHODS = {"Forward Euler": forward_euler, "RK4": rk4}


def steps_for(t_final, h):
    """Number of steps to reach t_final exactly. Refuses step sizes that don't divide T."""
    n = round(t_final / h)
    if abs(n * h - t_final) > 1e-9 * t_final:
        raise ValueError(f"h = {h} does not divide T = {t_final}")
    return n


# Applying a method to dy/dt = lambda*y gives y_{n+1} = R(h*lambda) y_n.
def R_euler(z):
    return 1 + z


def R_rk4(z):
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


STABILITY_FUNCTIONS = {"Forward Euler": R_euler, "RK4": R_rk4}


def max_stable_step(R, lam):
    """Largest h with |R(h*lam)| <= 1, found by bisection along the ray h*lam.
    Assumes Re(lam) < 0, so |R| < 1 for very small h."""
    lo, hi = 0.0, 1.0
    while abs(R(hi * lam)) <= 1.0:            # make sure hi is outside the region
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if abs(R(mid * lam)) <= 1.0:
            lo = mid
        else:
            hi = mid
    return lo