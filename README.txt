Part A - Topic 4: Simplified aircraft longitudinal modal dynamics

Requirements: Python 3.9+, numpy, scipy, matplotlib  (pip install numpy scipy matplotlib)

Reproduce everything:      python3 run_all.py      (about a minute)
Or one section at a time:  python3 a1_model_and_reference.py   (A1)
                           python3 a2_convergence.py           (A2)
                           python3 a3_stability.py             (A3)
                           python3 a4_solver_choice.py         (A4)

Files
  model.py          A, B, z(0), T, right-hand side, exact closed-form solution
  integrators.py    my own Forward Euler and RK4, stability functions, step-limit bisection
  output_utils.py   saving figures/tables
Outputs
  figures/  fig1..fig4 (pdf + png) used in the report
  results/  LaTeX tables included directly by the report, plus text logs
Reference solution: exact closed form (model.exact_solution), checked against
scipy expm and DOP853 (rtol 1e-13, atol 1e-15) in a1_model_and_reference.py.
Runtimes in A4 depend on the machine; RHS/step counts do not.