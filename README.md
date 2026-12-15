CNM2 Part A - Topic 4: Simplified aircraft longitudinal modal dynamics

Requirements: Python 3.10+ with numpy, scipy and matplotlib
  pip install numpy scipy matplotlib

Files
  model.py          A matrices (baseline/challenge), z(0), T, right-hand side, exact solution
  integrators.py    Forward Euler and RK4 (own implementations), stability functions
  output_utils.py   saving tables/figures to results/ and figures/
  a1.py             A1: eigenvalues, Table 1, equilibrium checks, reference check (expm)
  a2.py             A2: convergence study, Table 2, Figure 1
  a3_stability.py   A3: stability runs, Table 3, Figure 2
  a4.py             A4: RK45 vs Radau/BDF comparison, Table 4, Figure 3

Run order (from this folder; each script is independent but this matches the report):
  python a1.py
  python a2.py
  python a3_stability.py
  python a4.py

Outputs are written to results/ (tables, text) and figures/ (plots).
Runtimes in A4 depend on the machine; all other numbers are deterministic.
No generative-AI service is needed to run the code.