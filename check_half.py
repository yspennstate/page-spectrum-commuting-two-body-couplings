"""Brute-force checks for the half-system spectrum.

E Tr sigma^k = 2^{-nk} sum over X in {-1,1}^{m x k}, Z in {-1,1}^{L x k} of exp(-theta^2 |Q|^2 / 2),
Q_ij = sum_l (x_{il} - x_{i,l+1}) z_{jl}.  At late time only Q = 0 survives.

1. The pairs (pi, sigma) of set partitions with |pi| + |sigma| = k + 1 that balance are the plane
   trees, Narayana many for each |pi|.
2. For each tree the number of rows u with E(u^T D w)^2 = 8 equals 2^{|pi|} times the sum over pairs
   of z-vertices of 2^{1 - (x-vertices on the path)}; no row has a value strictly between 0 and 8.
3. Exact late-time moments at small size against the Marchenko-Pastur moments.
"""
import itertools
from math import comb

import numpy as np


def partitions(k):
    def rec(i, blocks):
        if i == k:
            yield [tuple(b) for b in blocks]
            return
        for b in blocks:
            b.append(i)
            yield from rec(i + 1, blocks)
            b.pop()
        blocks.append([i])
        yield from rec(i + 1, blocks)
        blocks.pop()
    yield from rec(0, [])


def labels(p, k):
    lab = [0] * k
    for i, b in enumerate(p):
        for l in b:
            lab[l] = i
    return lab


def trees(k):
    parts = list(partitions(k))
    for p in parts:
        a = labels(p, k)
        for s in parts:
            if len(p) + len(s) != k + 1:
                continue
            b = labels(s, k)
            bal = {}
            for l in range(k):                       # x_{a[l]} -> z_{b[l]} -> x_{a[l+1]}
                bal[a[l], b[l]] = bal.get((a[l], b[l]), 0) + 1
                e = (a[(l + 1) % k], b[l])
                bal[e] = bal.get(e, 0) - 1
            if not any(bal.values()):
                yield p, s, a, b


def x_vertices_on_path(a, b, k, c, d):
    """number of x vertices on the tree path between z vertices c and d"""
    adj = {}
    for l in range(k):
        adj.setdefault(("x", a[l]), set()).add(("z", b[l]))
        adj.setdefault(("z", b[l]), set()).add(("x", a[l]))
    seen = {("z", c): 0}
    todo = [("z", c)]
    while todo:
        v = todo.pop()
        for w in adj[v]:
            if w not in seen:
                seen[w] = seen[v] + 1
                todo.append(w)
    return seen[("z", d)] // 2


def energy(u, b, k, nz):
    s = [0] * nz
    for l in range(k):
        s[b[l]] += u[l] - u[(l + 1) % k]             # coefficient of z_l in u^T D z
    return sum(v * v for v in s)


def check_trees(kmax=7):
    for k in range(2, kmax + 1):
        count = {}
        bad = 0
        for p, s, a, b in trees(k):
            r = len(p)
            count[r] = count.get(r, 0) + 1
            es = [energy(u, b, k, len(s)) for u in itertools.product((-1, 1), repeat=k)]
            zero = es.count(0)
            eight = es.count(8)
            between = sum(1 for e in es if 0 < e < 8)
            pred = sum(2.0 ** (1 - x_vertices_on_path(a, b, k, c, d))
                       for c, d in itertools.combinations(range(len(s)), 2))
            if zero != 2 ** r or between or abs(eight - pred * 2 ** r) > 1e-9:
                bad += 1
        nar = {r: comb(k, r) * comb(k, r - 1) // k for r in range(1, k + 1)}
        print("k=%d trees by |pi| %s narayana %s, row-count failures %d"
              % (k, [count.get(r, 0) for r in range(1, k + 1)], list(nar.values()), bad), flush=True)


def late_moment(m, L, k):
    """2^{m(k-1)} E Tr sigma^k at late time, by summing over all X"""
    cube = np.array(list(itertools.product((-1, 1), repeat=k)))         # 2^k x k
    diff = cube - np.roll(cube, -1, axis=1)                             # x_l - x_{l+1}, per row of X
    kills = (diff @ cube.T) == 0                                        # [row of X, row of Z]
    total = 0
    for rows in itertools.combinations_with_replacement(range(len(cube)), m):
        mult = 1
        left = m
        for r in set(rows):
            c = rows.count(r)
            mult *= comb(left, c)
            left -= c
        nz = int(np.logical_and.reduce(kills[list(rows)], axis=0).sum())
        total += mult * nz ** L
    return total * 2.0 ** (m * (k - 1) - (m + L) * k)


def mp_moment(k, c):
    return sum(comb(k, r) * comb(k, r - 1) / k * c ** (r - 1) for r in range(1, k + 1))


if __name__ == "__main__":
    check_trees()
    for k, sizes in ((2, (4, 8, 12, 20)), (3, (4, 6, 8, 10)), (4, (3, 4, 5, 6))):
        print("k=%d  Marchenko-Pastur %.4f | exact at m=L: %s"
              % (k, mp_moment(k, 1.0), ["%d: %.4f" % (m, late_moment(m, m, k)) for m in sizes]), flush=True)
