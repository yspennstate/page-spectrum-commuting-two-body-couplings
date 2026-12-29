"""Numerical check of thm:atom: the mass at zero of mu_{c,s} is max(0, 1 - 1/c).

Solves G0 = 1/(1 + (1/eta) int S G1), G1 = 1/(1 + (c/eta) int S G0) on the grid of
window_law.py and prints int G0 d nu0, which tends to the mass at zero as eta -> 0.
"""
import numpy as np

import window_law as w


def mass(c, s, eta, tol=1e-9, itmax=200000):
    K, Kt, w0, plain = w.operators(s)
    n = len(w.GRID)
    G0 = np.ones((n, n))
    value = 1.0
    for it in range(itmax):
        G1 = 1 / (1 + (c / eta) * (Kt @ G0 @ K.T))
        new = 1 / (1 + (1 / eta) * (K @ G1 @ Kt.T))
        G0 = 0.5 * (G0 + new)
        v = float(w0 @ G0 @ plain)
        if it > 50 and abs(v - value) < tol * max(v, 1e-12):
            break
        value = v
    return float(w0 @ G0 @ plain), it


if __name__ == "__main__":
    for c in (0.5, 1.0, 2.0):
        for s in (0.0, -1.0):
            row = [mass(c, s, eta) for eta in (1e-1, 1e-2, 1e-3, 1e-4)]
            print(f"c={c} s={s} limit={max(0, 1 - 1 / c):.3f} "
                  + " ".join(f"{v:.4f}({i})" for v, i in row), flush=True)
