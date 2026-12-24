#!/usr/bin/env python3
"""Length-4 hand-traceable example: x = [1, 2, 13, 4], lam=10, delta=1."""
import numpy as np
from ad import (
    D2_matrix, gram_D2, whittaker, irls_huber, huber_then_tukey, mad_sigma,
    HUBER_K95, TUKEY_C95,
)
from texout import Macros, save, r, sci

x = np.array([1.0, 2.0, 13.0, 4.0])
lam = 10.0
delta = 1.0
# same 95%-efficiency ratio as the Gaussian defaults, with delta playing the role of 1.345 sigma
c_tukey = (TUKEY_C95 / HUBER_K95) * delta
N = 4
D = D2_matrix(N)
K = gram_D2(N)
A = np.eye(N) + lam * K
mac = Macros('ex1')

def mat_tex(M, d=0):
    rows = []
    for i in range(M.shape[0]):
        if d == 0:
            rows.append(' & '.join(f'{int(round(v))}' for v in M[i]))
        else:
            rows.append(' & '.join(r(v, d) for v in M[i]))
    body = ' \\\\\n'.join(rows)
    return '\\begin{bmatrix}\n' + body + '\n\\end{bmatrix}'

save('ex1_D2.tex', mat_tex(D) + '\n')
save('ex1_K.tex', mat_tex(K) + '\n')
save('ex1_A.tex', mat_tex(A) + '\n')

b_l2 = whittaker(x, lam)
r_l2 = x - b_l2
mac.add('ExOneLam', '10')
mac.add('ExOneDelta', '1')
mac.add('ExOneCTukey', r(c_tukey, 3))
mac.add('ExOneMad', r(mad_sigma(x), 3))
for i in range(4):
    mac.add(f'ExOneBL{i}', r(b_l2[i], 4))
    mac.add(f'ExOneRL{i}', r(r_l2[i], 4))

b_h, hist_h = irls_huber(x, lam, delta, max_iter=40, tol=1e-14)
b_hh, hist_hh, b_t, hist_t = huber_then_tukey(x, lam, delta, c_tukey, max_iter=40, tol=1e-14)
mac.add('ExOneHuberIters', str(len(hist_h) - 1))
mac.add('ExOneTukeyIters', str(len(hist_t) - 1))
for i in range(4):
    mac.add(f'ExOneBH{i}', r(b_h[i], 4))
    mac.add(f'ExOneRH{i}', r((x - b_h)[i], 4))
    mac.add(f'ExOneWH{i}', r(hist_h[-1]['w'][i], 4))
    mac.add(f'ExOneBT{i}', r(b_t[i], 4))
    mac.add(f'ExOneRT{i}', r((x - b_t)[i], 4))
    mac.add(f'ExOneWT{i}', r(hist_t[-1]['w'][i], 4))
mac.add('ExOneBLTwo', r(b_l2[2], 4))
mac.add('ExOneBHTwo', r(b_h[2], 4))
mac.add('ExOneBTTwo', r(b_t[2], 4))
mac.add('ExOneTrueTwo', '3')
mac.add('ExOnePullL', r(b_l2[2] - 3.0, 4))
mac.add('ExOnePullH', r(b_h[2] - 3.0, 4))

# first Huber reweighted solve, written out
w0 = hist_h[0]['w']
for i in range(4):
    mac.add(f'ExOneWzero{i}', r(w0[i], 4))
    mac.add(f'ExOneWXzero{i}', r(w0[i] * x[i], 4))

def iter_table(hist, title_w='w'):
    lines = [
        '\\begin{tabular}{c|cccc|cccc|cccc|c}',
        '\\toprule',
        'iter & $b_0$ & $b_1$ & $b_2$ & $b_3$ & $r_0$ & $r_1$ & $r_2$ & $r_3$ & $w_0$ & $w_1$ & $w_2$ & $w_3$ & $\\|\\Delta b\\|_\\infty$\\\\',
        '\\midrule',
    ]
    for h in hist:
        db = '---' if not np.isfinite(h['db']) else (sci(h['db'], 1) if h['db'] < 1e-3 else r(h['db'], 4))
        cols = [f"${h['iter']}$"]
        cols += [f"${r(v, 4)}$" for v in h['b']]
        cols += [f"${r(v, 4)}$" for v in h['r']]
        cols += [f"${r(v, 4)}$" for v in h['w']]
        cols += [f"${db}$"]
        lines.append(' & '.join(cols) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines) + '\n'

save('ex1_huber_iters.tex', iter_table(hist_h))
save('ex1_tukey_iters.tex', iter_table(hist_t))

# compact comparison table
cmp = [
    '\\begin{tabular}{l|cccc|c}',
    '\\toprule',
    'fit & $b_0$ & $b_1$ & $b_2$ & $b_3$ & $b_2-3$\\\\',
    '\\midrule',
    'true background & $1$ & $2$ & $3$ & $4$ & $0$\\\\',
    'ordinary $\\ell_2$ Whittaker & ' + ' & '.join(f'${r(v, 4)}$' for v in b_l2) + f' & ${r(b_l2[2]-3, 4)}$\\\\',
    'Huber IRLS & ' + ' & '.join(f'${r(v, 4)}$' for v in b_h) + f' & ${r(b_h[2]-3, 4)}$\\\\',
    'Huber $\\to$ Tukey & ' + ' & '.join(f'${r(v, 4)}$' for v in b_t) + f' & ${r(b_t[2]-3, 4)}$\\\\',
    '\\bottomrule',
    '\\end{tabular}\n',
]
save('ex1_compare.tex', '\n'.join(cmp))

# dense solve check of the ell_2 normal equations
b_check = np.linalg.solve(A, x)
mac.add('ExOneNormalErr', sci(np.max(np.abs(b_check - b_l2))))
mac.save()
print('ex1 l2', b_l2)
print('ex1 huber', b_h, 'iters', len(hist_h) - 1)
print('ex1 tukey', b_t, 'iters', len(hist_t) - 1)
print('c_tukey', c_tukey)
