#!/usr/bin/env python3
"""Regenerate every number, table and figure used by polyphase_notes.tex.
Run from the scripts/ directory:  python3 make_all.py [--no-selftest]
Order matters: fig_misc.py needs generated/pqmf_proto.npy written by ex3_cmfb.py."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
steps = ["ex1_dft1d.py", "ex2_dft2d.py", "ex3_cmfb.py", "fig_misc.py"]
if "--no-selftest" not in sys.argv:
    steps = ["selftest.py"] + steps
for s in steps:
    print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, s], cwd=here, check=True)
print("done: generated/ and figures/ are up to date")
