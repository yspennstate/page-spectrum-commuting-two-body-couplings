"""Two checks for the half-system paper (seconds, small sizes).

1. sigma is real symmetric and commutes with the flip of all kept qubits; in the two sectors the
   eigenvalues of 2^m sigma are 2^(2-L) s^2 with s the singular values of cos(phi) and sin(phi)
   over half cubes.  Compared with the full matrix, then the level spacing inside each sector.
2. Exact finite-size moments 2^(m(k-1)) E Tr sigma^k, by summing over the composition of the
   rows of signs.
"""
import itertools
from math import exp, lgamma, log, pi

import numpy as np


def cube(m):
    return 1.0 - 2.0 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)


def half_cube(m):
    c = cube(m)
    return c[c[:, m - 1] > 0]


def full_spectrum(W, m, L):
    s = np.linalg.svd(np.exp(-1j * (cube(m) @ W @ cube(L).T)), compute_uv=False)
    return np.sort(np.concatenate([s ** 2 * 2.0 ** (-L), np.zeros(2 ** m - len(s))]))


def sector_spectra(W, m, L):
    phase = half_cube(m) @ W @ half_cube(L).T
    return [np.sort(np.linalg.svd(f(phase), compute_uv=False) ** 2 * 2.0 ** (2 - L)) for f in (np.cos, np.sin)]


def ratios(levels):
    s = np.diff(levels)
    cut = len(s) // 10
    s = s[cut:len(s) - cut]
    return np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])


def exact_moment(k, m, L, lam2):
    """2^(m(k-1)) E Tr sigma^k for Gaussian couplings, lambda^2 = lam2"""
    types = np.array([(1,) + t for t in itertools.product((1, -1), repeat=k - 1)], float)
    beta2 = ((types - np.roll(types, -1, axis=1)) @ types.T) ** 2          # beta(u, w)^2
    T = len(types)
    comps = []
    for bars in itertools.combinations(range(m + T - 1), T - 1):
        e = (-1,) + bars + (m + T - 1,)
        comps.append([e[i + 1] - e[i] - 1 for i in range(T)])
    N = np.array(comps, float)
    lg = np.array([lgamma(i + 1) for i in range(m + 1)])
    logmult = lg[m] - lg[N.astype(int)].sum(axis=1)
    inner = np.exp(-lam2 / 8 * (N @ beta2)).sum(axis=1)
    logs = logmult + L * np.log(inner)
    top = logs.max()
    log_total = top + np.log(np.exp(logs - top).sum())
    n = m + L
    return float(exp(log_total + (m + L - n * k + m * (k - 1)) * log(2)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for m, L in ((5, 5), (5, 7), (7, 5)):
        W = rng.uniform(0, 2 * pi, (m, L))
        full = full_spectrum(W, m, L)
        both = np.concatenate(sector_spectra(W, m, L))
        both = np.sort(np.concatenate([np.zeros(2 ** m - len(both)), both]))
        sig = np.exp(-1j * (cube(m) @ W @ cube(L).T))
        sig = sig @ sig.conj().T / 2.0 ** (m + L)
        print("m,L", m, L, "max |full - sectors|", f"{np.abs(full - both).max():.1e}",
              "max |Im sigma|", f"{np.abs(sig.imag).max():.1e}",
              "flip", f"{np.abs(sig - sig[::-1, ::-1]).max():.1e}")
    inside, whole = [], []
    for _ in range(6):
        W = rng.uniform(0, 2 * pi, (10, 10))
        parts = sector_spectra(W, 10, 10)
        for p in parts:
            inside.extend(ratios(np.sqrt(p)))
        whole.extend(ratios(np.sqrt(np.sort(np.concatenate(parts)))))
    print("spacing ratio inside a sector %.4f, both sectors together %.4f" % (np.mean(inside), np.mean(whole)))
    two = []
    for _ in range(20):
        ev = []
        for _ in range(2):
            H = rng.standard_normal((500, 500))
            ev.extend(np.linalg.eigvalsh(H + H.T))
        two.extend(ratios(np.sort(ev)))
    print("two independent real symmetric matrices merged: %.4f" % np.mean(two))
    for m in (10, 20, 40, 80, 160):
        lam2 = log(2 * m) / m
        print("m=L=%4d s=0  k=2 %.4f  k=3 %.3f" % (m, exact_moment(2, m, m, lam2), exact_moment(3, m, m, lam2)),
              flush=True)
