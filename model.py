"""
model.py - the ODE model for Topic 4 (simplified aircraft longitudinal modal dynamics).

    dz/dt = A z + B * delta_e(t)

z = (z1, z2, z3, z4) are nondimensional modal coordinates and t is nondimensional time.
(z1, z2) is the slow, lightly damped oscillatory mode.
(z3, z4) is the fast, well damped oscillatory mode.
The two modes are uncoupled in this idealised surrogate model.
"""

import numpy as np

# Baseline system matrix, exactly as printed in the brief.
A_BASELINE = np.array([
    [-0.08,  0.20,  0.00,  0.00],
    [-0.20, -0.08,  0.00,  0.00],
    [ 0.00,  0.00, -1.20,  2.00],
    [ 0.00,  0.00, -2.00, -1.20],
])

# Elevator input vector (only used for forced runs; delta_e = 0 in A1-A3).
B = np.array([0.0, 1.0, 0.0, 1.0])

# Initial state and final time used throughout Part A.
Z0 = np.array([1.0, 0.0, 1.0, 0.0])
T_FINAL = 30.0


def make_A(fast_scale=1.0):
    """Return A with the bottom-right (fast mode) 2x2 block multiplied by fast_scale.
    fast_scale = 1  -> baseline
    fast_scale = 20 -> challenge case"""
    A = A_BASELINE.copy()
    A[2:4, 2:4] *= fast_scale
    return A


A_CHALLENGE = make_A(20.0)
CASES = {"baseline": A_BASELINE, "challenge": A_CHALLENGE}


def make_rhs(A, elevator=None):
    """Return f(t, z) = A z + B delta_e(t).
    elevator is a function delta_e(t); None means delta_e = 0."""
    def rhs(t, z):
        dzdt = A @ z
        if elevator is not None:
            dzdt = dzdt + B * elevator(t)
        return dzdt
    return rhs


def exact_solution(t, A, z0=Z0):
    """Closed-form solution of dz/dt = A z (no elevator input).

    Each 2x2 block of A has the form [[a, b], [-b, a]]. Its solution is a rotation
    at angular frequency b inside an exponential envelope exp(a t):
        p(t) = exp(a t) * ( p0 cos(b t) + q0 sin(b t))
        q(t) = exp(a t) * (-p0 sin(b t) + q0 cos(b t))
    Returns an array of shape (len(t), 4)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    z = np.zeros((len(t), 4))
    for i in (0, 2):                                  # first row of each 2x2 block
        a, b = A[i, i], A[i, i + 1]
        # Make sure the block really has the [[a, b], [-b, a]] form this formula needs.
        assert np.isclose(A[i + 1, i], -b) and np.isclose(A[i + 1, i + 1], a)
        p0, q0 = z0[i], z0[i + 1]
        envelope = np.exp(a * t)
        z[:, i]     = envelope * ( p0 * np.cos(b * t) + q0 * np.sin(b * t))
        z[:, i + 1] = envelope * (-p0 * np.sin(b * t) + q0 * np.cos(b * t))
    return z