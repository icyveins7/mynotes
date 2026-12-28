#!/usr/bin/env python3
"""Regenerate every number, table and figure used by anomaly_detection.tex.
Run from the scripts/ directory:  python3 make_all.py [--no-selftest]
"""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
steps = ['ex1_length4.py', 'ex2_realistic.py', 'ex3_pspline.py', 'ex4_plateau.py', 'fig_all.py']
if '--no-selftest' not in sys.argv:
    steps = ['selftest.py'] + steps
for s in steps:
    print(f'=== {s}', flush=True)
    subprocess.run([sys.executable, s], cwd=here, check=True)
print('done: generated/ and figures/ are up to date')
