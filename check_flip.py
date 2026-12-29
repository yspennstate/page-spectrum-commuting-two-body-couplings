"""Checks for the magnetization insertions (independent of the other scripts).

1. Counting.  For every plane tree with k <= 7 edges and every set of one or two flipped corners:
   one flip at corner l: E_a(u) is never below 4, takes no value strictly between 4 and 12, and
     #{u: E=4} / |R| = sum over odd-depth vertices w of rho^(d(v_l, w) - 1);
   two flips p, q: #{u: E=0} / |R| = rho^d(v_p, v_q).   rho = 2^(-1/2).
2. Finite size.  Exact E of 2^m Tr[U(x1) s U(x2) s], s = sigma, U(x) = exp(i x sum X / sqrt m),
   against its limit, for m = L.
"""
import itertools
from cmath import exp as cexp
from math import exp, lgamma, log, sqrt

import numpy as np


def walks(k):
    """closed walks around plane trees with k edges: (depth, rows, cols, adjacency)"""
    def dyck(open_, close, word):
        if open_ == close == k:
            yield word
            return
        if open_ < k:
            yield from dyck(open_ + 1, close, word + "(")
        if close < open_:
            yield from dyck(open_, close + 1, word + ")")

    for word in dyck(0, 0, ""):
        stack, seq, adj, depth, new = [0], [0], {0: set()}, {0: 0}, 1
        for ch in word:
            if ch == "(":
                v = new
                new += 1
                adj[v] = {stack[-1]}
                adj[stack[-1]].add(v)
                depth[v] = len(stack)
                stack.append(v)
            else:
                stack.pop()
            seq.append(stack[-1])
        # seq has 2k+1 entries; even positions are rows (even depth), odd positions columns
        yield depth, seq[0:2 * k:2], seq[1:2 * k:2], adj


def distances(adj):
    out = {}
    for s in adj:
        d, front = {s: 0}, [s]
        while front:
            nxt = []
            for v in front:
                for w in adj[v]:
                    if w not in d:
                        d[w] = d[v] + 1
                        nxt.append(w)
            front = nxt
        out[s] = d
    return out


def check_counting(kmax=7):
    rho = 2 ** -0.5
    checked = 0
    for k in range(1, kmax + 1):
        U = np.array(list(itertools.product((1, -1), repeat=k)))
        for depth, rows, cols, adj in walks(k):
            d = distances(adj)
            col_v = sorted(set(cols))
            row_v = sorted(set(rows))
            signs = np.array(list(itertools.product((1, -1), repeat=len(col_v))))
            Q = signs[:, [col_v.index(c) for c in cols]]             # sign vectors constant on columns
            nR = 2 ** len(row_v)
            for flips in itertools.chain(itertools.combinations(range(k), 1), itertools.combinations(range(k), 2)):
                a = np.ones(k, int)
                a[list(flips)] = -1
                beta = U @ Q.T - np.roll(U * a, -1, axis=1) @ Q.T     # sum_l (u_l - u_{l+1} a_{l+1}) w_l
                E = (beta ** 2).mean(axis=1)
                if len(flips) == 1:
                    assert E.min() >= 4 - 1e-9 and not np.any((E > 4 + 1e-9) & (E < 12 - 1e-9))
                    want = sum(rho ** (d[rows[flips[0]]][w] - 1) for w in col_v)
                    got = np.sum(np.abs(E - 4) < 1e-9) / nR
                else:
                    want = rho ** d[rows[flips[0]]][rows[flips[1]]]
                    got = np.sum(E < 1e-9) / nR
                assert abs(want - got) < 1e-9, (k, rows, cols, flips, want, got)
                checked += 1
    return checked


def compositions(m, T):
    if T == 1:
        yield np.array([[m]])
        return
    for first in range(m + 1):
        for rest in compositions(m - first, T - 1):
            yield np.column_stack([np.full(len(rest), first), rest])


def finite_two(m, L, s, x1, x2):
    """E of 2^m Tr[U(x1) sigma U(x2) sigma]"""
    n = m + L
    lam2 = (log(n) + s) / L
    theta2 = lam2 / 4
    vec = [np.array(v) for v in itertools.product((1, -1), repeat=2)]
    kept = [(u, a) for u in vec if u[0] == 1 for a in vec]           # u and -u give the same weights
    other = vec                                                        # no rotation on the other side
    B2 = np.array([[(np.dot(u, w) - np.dot(np.roll(u * a, -1), w)) ** 2 for w in other] for u, a in kept], float)
    ang = np.array([x1, x2]) / sqrt(m)
    tan = 1j * np.tan(ang)
    weight = np.array([np.prod([tan[l] for l in range(2) if a[l] < 0] or [1]) for u, a in kept], complex)
    rows, which = np.unique(B2, axis=0, return_inverse=True)     # equal energy profiles: add the weights
    w = np.array([weight[which.ravel() == i].sum() for i in range(len(rows))])
    logw = np.log(np.where(w == 0, 1e-300, w))                  # 0^0 = 1, 0^n = 0 for n > 0
    lg = np.array([lgamma(i + 1) for i in range(m + 1)])
    const = (m * np.log(np.cos(ang)).sum() + m * log(2)              # cos^m, sign of u
             + (m - 2 * n) * log(2))                                   # 2^(m(k-1)) 2^(-nk), k = 2
    total = 0j
    for first in range(m + 1):
        N = np.vstack(list(compositions(m - first, len(rows) - 1)))
        C = np.column_stack([np.full(len(N), first), N])
        inner = np.exp(-theta2 / 2 * (C @ rows)).sum(axis=1)
        logs = lg[m] - lg[C].sum(axis=1) + C @ logw + L * np.log(inner) + const
        total += np.exp(logs).sum()
    return total


def limit_two(s, x1, x2):
    """sum over the two trees with two edges; c = 1"""
    kappa = exp(-s) / 2
    rho = 2 ** -0.5
    total = 0j
    for depth, rows, cols, adj in walks(2):
        d = distances(adj)
        col_v, row_v = sorted(set(cols)), sorted(set(rows))
        xs = [x1, x2]
        W1 = sum(2 ** (1 - d[v][w] / 2) for v, w in itertools.combinations(col_v, 2))
        W0 = sum(2 ** (1 - d[v][w] / 2) for v, w in itertools.combinations(row_v, 2))
        mean = sum(xs[l] * sqrt(kappa) * sum(rho ** (d[rows[l]][w] - 1) for w in col_v) for l in range(2))
        var = sum(xs[p] * xs[q] * rho ** d[rows[p]][rows[q]] for p in range(2) for q in range(2))
        total += cexp(kappa * (W0 + W1) + 1j * mean - var / 2)
    return total


if __name__ == "__main__":
    print("counting identities hold in", check_counting(), "cases (tree, flip set)")
    for s, x1, x2 in ((1.0, 1.0, 0.5), (1.0, 1.0, -1.0)):
        lim = limit_two(s, x1, x2)
        print("s=%g x=(%g,%g)  limit %.4f%+.4fi" % (s, x1, x2, lim.real, lim.imag))
        for m in (8, 16, 32, 64, 128, 256):
            v = finite_two(m, m, s, x1, x2)
            print("   m=%2d  exact %.4f%+.4fi  |diff| %.4f" % (m, v.real, v.imag, abs(v - lim)), flush=True)
