#!/usr/bin/env python3
"""Regenerate every number, table and figure used by anomaly_detection.tex.
Run from the scripts/ directory:  python3 make_all.py [--no-selftest]
"""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
steps = ['ex1_length4.py', 'ex2_realistic.py', 'ex3_pspline.py', 'ex4_plateau.py',
         'ex5_plateau_height.py', 'ex6_charbonnier.py', 'ex7_cheap_filters.py',
         'fig_all.py']
if '--no-selftest' not in sys.argv:
    steps = ['selftest.py'] + steps
for s in steps:
    print(f'=== {s}', flush=True)
    subprocess.run([sys.executable, s], cwd=here, check=True)

# Re-check the same-width height experiment after the macros and figure exist.
if '--no-selftest' not in sys.argv:
    print('=== plateau-height self-test', flush=True)
    sys.path.insert(0, here)
    from ex5_plateau_height import (
        WIDTH, HEIGHT_MOD, HEIGHT_TALL, HEIGHT_SCALE, LC, CENTRE,
        fit_record, summarise, check_outcomes,
    )
    fit_mod = fit_record(WIDTH, HEIGHT_MOD)
    fit_tall = fit_record(WIDTH, HEIGHT_TALL)
    fit_hi = fit_record(WIDTH, HEIGHT_SCALE)
    fit_2lc = fit_record(WIDTH, HEIGHT_TALL, lc=2.0 * LC)
    st_mod = summarise(fit_mod)
    st_tall = summarise(fit_tall)
    st_hi = summarise(fit_hi)
    st_mod['c'] = fit_mod['c']
    st_tall['c'] = fit_tall['c']
    bow_lc = float(fit_tall['b_h'][CENTRE] - fit_tall['rec']['bg'][CENTRE])
    bow_2lc = float(fit_2lc['b_h'][CENTRE] - fit_2lc['rec']['bg'][CENTRE])
    check_outcomes(st_mod, st_tall, st_mod, st_hi, bow_lc, bow_2lc)
    print('plateau-height self-test passed')

print('done: generated/ and figures/ are up to date')
