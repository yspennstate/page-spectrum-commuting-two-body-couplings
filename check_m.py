import numpy as np
from math import comb, lgamma, log, exp
from check_half import trees, x_vertices_on_path
import itertools

def limit_moment(k, c, kappa):
    total = 0.0
    for p, s, a, b in trees(k):
        wz = sum(2.0 ** (1 - x_vertices_on_path(a, b, k, i, j)) for i, j in itertools.combinations(range(len(s)), 2))
        wx = sum(2.0 ** (1 - x_vertices_on_path(b, a, k, i, j)) for i, j in itertools.combinations(range(len(p)), 2))
        total += c ** (len(p) - 1) * exp(kappa * (wz + wx))
    return total

def m4_formula(c, q):
    return (1 + c**3) * exp(6*q) + (c + c*c) * (4*exp(4*q) + 2*exp(3.5*q))

def second_moment_exact(m, L, s):
    lam2 = (log(m + L) + s) / L
    h = np.arange(m + 1)
    lg = np.array([lgamma(m + 1) - lgamma(i + 1) - lgamma(m - i + 1) for i in h])
    return float(np.exp(lg + L * np.log((1 + np.exp(-2 * lam2 * h)) / 2)).sum())

for c, q in ((1.0, 0.3), (0.5, 0.7)):
    print("M4 trees %.10f formula %.10f | M3 %.10f %.10f" % (limit_moment(4, c, q), m4_formula(c, q),
          limit_moment(3, c, q), (1 + c*c)*exp(3*q) + 3*c*exp(2*q)))
s = 0.0
print("M2 limit %.5f" % (2 * exp(exp(-s) / 2)), ["m=%d: %.5f" % (m, second_moment_exact(m, m, s)) for m in (10**2, 10**3, 10**4, 10**5, 10**6)])
