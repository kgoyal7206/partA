"""Reproduces every Part A result. Run:  python3 run_all.py"""
import a1
import a2_convergence
import a3
import a4

for module in [a1, a2_convergence, a3, a4]:
    print(f"\n===== {module.__name__} =====")
    module.main()