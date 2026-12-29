"""The limit law mu_{c,s} of the window, from the two equations of the variance profile.

Rows y=(x,z) have law gamma_kappa x gamma, columns gamma x gamma_kappa, profile m(x,x') m(z,z').
On a grid the operator f -> int m(x,x') f(x') gamma(dx') is the Gaussian transition matrix K, so
both integrals are two small matrix products.  usage: python window_law.py   (checks the moments)
"""
import numpy as np

RHO = 2 ** -0.5
H = 0.2
GRID = np.arange(-7.0, 9.0 + H / 2, H)


def operators(s):
    kappa = np.exp(-s) / 2
    var = 1 - RHO ** 2
    K = np.exp(-(GRID[None, :] - RHO * GRID[:, None]) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var) * H
    tilt = np.exp(np.sqrt(2 * kappa) * GRID - kappa)
    Kt = K * tilt[None, :]
    w = np.exp(-GRID ** 2 / 2) / np.sqrt(2 * np.pi) * H
    return K, Kt, w * tilt, w


def moments(c, s, kmax):
    """M_1..M_kmax from the equations as power series in t"""
    K, Kt, wt, w = operators(s)
    N = len(GRID)
    G0 = [np.ones((N, N))]
    G1 = [np.ones((N, N))]
    A0, A1, out = [], [], []
    for k in range(1, kmax + 1):
        A1.append(K @ G1[k - 1] @ Kt.T)                     # int S G1 dnu1, order k-1
        A0.append(Kt @ G0[k - 1] @ K.T)                     # int S G0 dnu0, order k-1
        G0.append(sum(A1[j] * G0[k - 1 - j] for j in range(k)))
        G1.append(c * sum(A0[j] * G1[k - 1 - j] for j in range(k)))
        out.append(float(wt @ G0[k] @ w))
    return out


def density(lams, c, s, eps=0.03, tol=1e-6, itmax=4000):
    """density of mu_{c,s} smoothed by a Cauchy law of width eps, at the increasing points lams"""
    K, Kt, wt, w = operators(s)
    G0 = np.ones((len(GRID), len(GRID)), complex)
    out = []
    for lam in lams[::-1]:                                   # from large to small, warm start
        t = 1 / (lam + 1j * eps)
        last = None
        for _ in range(itmax):
            G1 = 1 / (1 - t * c * (Kt @ G0 @ K.T))
            new = 1 / (1 - t * (K @ G1 @ Kt.T))
            G0 = 0.5 * G0 + 0.5 * new
            value = t * (wt @ G0 @ w)
            if last is not None and abs(value - last) < tol * (abs(value) + 1e-3):
                break
            last = value
        out.append(max(0.0, float(-value.imag / np.pi)))
    return np.array(out[::-1])


if __name__ == "__main__":
    import itertools

    from check_half import trees, x_vertices_on_path

    def tree_sum(k, c, s):
        total = 0.0
        for p, q, a, b in trees(k):
            full = sum(2.0 ** (1 - x_vertices_on_path(a, b, k, i, j)) for i, j in itertools.combinations(range(len(q)), 2))
            full += sum(2.0 ** (1 - x_vertices_on_path(b, a, k, i, j)) for i, j in itertools.combinations(range(len(p)), 2))
            total += c ** (len(p) - 1) * np.exp(np.exp(-s) / 2 * full)
        return total

    for c, s in ((1.0, 0.0), (1.0, -1.0), (0.5, 1.0)):
        got = moments(c, s, 4)
        want = [tree_sum(k, c, s) for k in range(1, 5)]
        print("c=%g s=%g  grid %s" % (c, s, np.round(got, 4)))
        print("          trees %s" % np.round(want, 4))
    lams = np.linspace(0.05, 8, 120)
    for s in (-1.0, 0.0, 1.0):
        d = density(lams, 1.0, s)
        print("s=%g  mass on (0.05, 8): %.3f" % (s, float(d.sum() * (lams[1] - lams[0]))), flush=True)
