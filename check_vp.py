"""Check: the window moments M_k(c, s) are the moments of a Wishart matrix with a variance profile.

Rows carry y = (x, z) drawn from N(sqrt(2 kappa), 1) x N(0, 1), columns y' from N(0, 1) x N(sqrt(2 kappa), 1),
and the variance of an entry is M(x, x') M(z, z'), M the Mehler kernel of correlation 1/sqrt 2.
The moments are computed from the self-consistent equations as power series, on Gauss-Hermite nodes,
and compared with the sums over plane trees.    usage: python check_vp.py
"""
import itertools

import numpy as np

from check_half import trees, x_vertices_on_path

RHO = 2 ** -0.5


def mehler(x, y):
    r2 = RHO * RHO
    return np.exp(-(r2 * x * x - 2 * RHO * x * y + r2 * y * y) / (2 * (1 - r2))) / np.sqrt(1 - r2)


def tree_moment(k, c, kappa):
    total = 0.0
    for p, s, a, b in trees(k):
        w = sum(2.0 ** (1 - x_vertices_on_path(a, b, k, i, j)) for i, j in itertools.combinations(range(len(s)), 2))
        w += sum(2.0 ** (1 - x_vertices_on_path(b, a, k, i, j)) for i, j in itertools.combinations(range(len(p)), 2))
        total += c ** (len(p) - 1) * np.exp(kappa * w)
    return total


def inverse_series(u):
    """power series of 1/(1 - u), u without constant term; arrays (K+1, n, n)"""
    out = np.zeros_like(u)
    out[0] = 1
    for k in range(1, len(u)):
        out[k] = sum(u[j] * out[k - j] for j in range(1, k + 1))
    return out


def profile_moments(K, c, kappa, n=80):
    t, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    plain, moved = t, t + np.sqrt(2 * kappa)          # nodes of N(0,1) and of the shifted law
    # row (even vertex): x shifted, z plain.  column (odd vertex): x plain, z shifted.
    to_col_x = mehler(moved[:, None], plain[None, :]) * w[None, :]
    to_col_z = mehler(plain[:, None], moved[None, :]) * w[None, :]
    to_row_x = mehler(plain[:, None], moved[None, :]) * w[None, :]
    to_row_z = mehler(moved[:, None], plain[None, :]) * w[None, :]
    even = np.zeros((K + 1, n, n))
    odd = np.zeros((K + 1, n, n))
    even[0] = odd[0] = 1
    for _ in range(K):
        u = np.zeros_like(even)
        v = np.zeros_like(odd)
        for k in range(1, K + 1):
            u[k] = to_col_x @ odd[k - 1] @ to_col_z.T
            v[k] = c * (to_row_x @ even[k - 1] @ to_row_z.T)
        even, odd = inverse_series(u), inverse_series(v)
    return [float(w @ even[k] @ w) for k in range(K + 1)]


if __name__ == "__main__":
    for c, kappa in ((1.0, 0.2), (0.5, 0.35), (2.0, 0.1), (0.0, 0.4)):
        got = profile_moments(5, c, kappa)
        for k in range(1, 6):
            want = tree_moment(k, c, kappa)
            print("c=%g kappa=%g k=%d trees %.10f profile %.10f rel %.1e" % (c, kappa, k, want, got[k],
                                                                           abs(got[k] / want - 1)))
