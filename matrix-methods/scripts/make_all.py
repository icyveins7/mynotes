#!/usr/bin/env python3
"""Regenerate every number, table and figure used by matrix_methods.tex.
Run from the scripts/ directory:  python3 make_all.py [--no-selftest]
"""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
# selftest covers dense and banded solves; ex2 writes the 6x6 banded factorisation,
# the banded forward/backward traces, and the packed (p+1) x n storage.
steps = ['ex0_prelim.py', 'ex1_cholesky4.py', 'ex2_banded.py', 'ex3_ldlt.py', 'fig_all.py']
if '--no-selftest' not in sys.argv:
    steps = ['selftest.py'] + steps
for s in steps:
    print(f'=== {s}', flush=True)
    subprocess.run([sys.executable, s], cwd=here, check=True)
print('done: generated/ and figures/ are up to date')
