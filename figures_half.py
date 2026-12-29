"""Figures for the half-system paper (needs check_sectors.py).  usage: python figures_half.py OUTDIR [--small]

Needs numpy, matplotlib and check_half.py (in this folder or its parent).  Full run: real matrices up to
1024 x 1024, and complex 2048 x 2048 for the random-state comparison.  --small uses tiny sizes to test that everything runs.
"""
import functools
import itertools
import json
import os
import sys
from math import lgamma, log, pi, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_half import trees, x_vertices_on_path  # noqa: E402
from check_sectors import exact_moment, half_cube, ratios as gap_ratios  # noqa: E402
from window_law import density as window_density  # noqa: E402

SMALL = "--small" in sys.argv
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261224)
M = 5 if SMALL else 11                     # half size for the histograms
SIZES = (3, 4, 5) if SMALL else (6, 7, 8, 9, 10, 11)
REPS = 2 if SMALL else 8
NUM = {}


def cube(m):
    return 1.0 - 2.0 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)


def phases(m, L, ratio=None, G=None):
    """phi_xz over half cubes; ratio = lambda^2 L / log n, None for uniform phases.

    A_xz = exp(-i phi_xz) and phi is odd in x and in z, so sigma splits into the even and odd
    functions of x, with matrices cos(phi) and sin(phi) a quarter the size of A."""
    n = m + L
    if ratio is None:
        W = rng.uniform(0, 2 * pi, (m, L))
    else:
        W = sqrt(ratio * log(n) / L) / 2 * (rng.standard_normal((m, L)) if G is None else G)
    return half_cube(m) @ W @ half_cube(L).T


def sectors(phi, m, L):
    """eigenvalues of 2^m sigma in the even and in the odd sector"""
    out = []
    for f in (np.cos, np.sin):
        s = np.linalg.svd(f(phi), compute_uv=False)
        out.append(s ** 2 * 2.0 ** (2 - L))
    return out


def spectrum(phi, m, L):
    """eigenvalues of 2^m sigma, both sectors, with the zeros"""
    lam = np.concatenate(sectors(phi, m, L))
    return np.sort(np.concatenate([lam, np.zeros(2 ** m - len(lam))]))


def pool(m, L, ratio=None, reps=REPS):
    return [spectrum(phases(m, L, ratio), m, L) for _ in range(reps)]


def mp_density(x, c):
    lo, hi = (1 - sqrt(c)) ** 2, (1 + sqrt(c)) ** 2
    y = np.zeros_like(x)
    ins = (x > lo) & (x < hi)
    y[ins] = np.sqrt((x[ins] - lo) * (hi - x[ins])) / (2 * pi * c * x[ins])
    return y


def mp_cdf(x, c):
    g = np.linspace(0, (1 + sqrt(c)) ** 2, 400001)[1:]
    d = mp_density(g, c)
    cum = np.cumsum(d) * (g[1] - g[0])
    atom = max(0.0, 1 - 1 / c)
    cum *= (1 - atom) / cum[-1]
    return atom + np.interp(x, g, cum, left=0.0, right=cum[-1])


def ks(lam, c):
    lam = lam[lam > 1e-9]
    atom = max(0.0, 1 - 1 / c)
    emp = atom + np.arange(1, len(lam) + 1) / len(lam) * (1 - atom)
    return float(np.max(np.abs(emp - mp_cdf(lam, c))))


def entropy(lam, m):
    p = lam[lam > 1e-14] / 2.0 ** m
    return float(-(p * np.log(p)).sum())


def distance(lam):
    return float(np.abs(lam - 1).mean())


def save(name, xlabel, ylabel, legend=True, log_y=False, log_x=False):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if log_y:
        plt.yscale("log")
        from matplotlib.ticker import LogFormatterSciNotation
        plt.gca().yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(2, 0.4)))
    if log_x:
        plt.xscale("log")
    if legend:
        plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name + ".png"), dpi=170)
    plt.close()
    print(name, flush=True)


def new():
    plt.figure(figsize=(6, 3.8))


def hist(name, m, L, ratio=None, c_line=True):
    c = 2.0 ** (m - L)
    lam = np.concatenate(pool(m, L, ratio))
    new()
    hi = (1 + sqrt(c)) ** 2 * 1.15
    pos = lam[lam > 1e-9]
    plt.hist(pos, bins=60, range=(0, hi), weights=np.full(len(pos), 1 / len(lam) / (hi / 60)), color="0.75",
             label="quench, %d draws" % REPS)
    x = np.linspace(1e-3, hi, 800)
    if c_line:
        plt.plot(x, mp_density(x, c), "k", label="Marchenko-Pastur, $c=%g$" % c)
    plt.ylim(0, min(plt.ylim()[1], 2.5))
    save(name, r"eigenvalue of $2^m\sigma$", "density")


RATIOS = (0.25, 0.5, 1.0, 1.5, 3.0, None)
TIMES = np.linspace(0.05, 3.0, 8 if SMALL else 30)

# 1-4: late-time spectra at four values of c
hist("h01_spectrum_late", M, M)
hist("h02_spectrum_c_half", M - 1, M)
hist("h03_spectrum_c_two", M, M - 1)
hist("h04_spectrum_c_quarter", M - 2, M)

# 5-7: spectrum against time
fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
for ax, r in zip(axes.ravel(), RATIOS):
    lam = np.concatenate(pool(M - 1, M - 1, r))
    ax.hist(np.clip(lam, 0, 6), bins=60, range=(0, 6), density=True, color="0.75")
    x = np.linspace(0.02, 4, 300)
    ax.plot(x, mp_density(x, 1.0), "k", lw=1)
    ax.set_title("late" if r is None else r"$\lambda^2L=%g\,\log n$" % r, fontsize=12)
    ax.set_ylim(0, 1.6)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "h05_spectrum_times.png"), dpi=170)
plt.close()
new()
for r in RATIOS:
    lam = pool(M - 1, M - 1, r, 1)[0]
    plt.plot(lam, np.arange(1, len(lam) + 1) / len(lam), label="late" if r is None else "%g log n" % r)
x = np.linspace(0, 5, 500)
plt.plot(x, mp_cdf(x, 1.0), "k--", label="Marchenko-Pastur")
plt.xlim(0, 5)
save("h06_cdf_times", r"eigenvalue of $2^m\sigma$", "distribution function")
new()
for m in SIZES[1::2]:
    plt.plot(TIMES, [ks(pool(m, m, r, 1)[0], 1.0) for r in TIMES], label="$m=L=%d$" % m)
save("h07_ks_time", r"$\lambda^2L/\log n$", "Kolmogorov distance to Marchenko-Pastur", log_y=True)

# 8: convergence with size at late time
new()
means = [np.mean([ks(l, 1.0) for l in pool(m, m)]) for m in SIZES]
plt.plot(SIZES, means, "o-", label="quench")
haar = []
for m in SIZES:
    d = 2 ** m
    v = []
    for _ in range(REPS):
        H = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / sqrt(2 * d)
        v.append(ks(np.sort(np.linalg.svd(H, compute_uv=False) ** 2), 1.0))
    haar.append(np.mean(v))
plt.plot(SIZES, haar, "s--", label="random state")
NUM["ks_late"] = list(map(float, means))
save("h08_ks_size", "$m=L$", "Kolmogorov distance", log_y=True)

# 9-10: trace distance
new()
for m in SIZES[1::2]:
    plt.plot(TIMES, [distance(pool(m, m, r, 1)[0]) for r in TIMES], label="$m=L=%d$" % m)
plt.axhline(3 * sqrt(3) / (2 * pi), color="k", ls="--", label=r"$3\sqrt{3}/(2\pi)$")
save("h09_distance_time", r"$\lambda^2L/\log n$", r"trace norm of $\sigma-2^{-m}I$")
n = 2 * SIZES[-1] - 2
ms = range(1, n)
new()
plt.plot(list(ms), [distance(pool(m, n - m, None, 1)[0]) if m <= n - 1 else 0 for m in ms], "o", label="quench, $n=%d$" % n)
H_vals = []
for m in ms:
    d, D = 2 ** m, 2 ** (n - m)
    if d <= D:
        x = np.linspace(1e-6, (1 + sqrt(d / D)) ** 2, 200001)
        H_vals.append(float(np.sum(np.abs(x - 1) * mp_density(x, d / D)) * (x[1] - x[0])))
    else:
        x = np.linspace(1e-6, (1 + sqrt(d / D)) ** 2, 200001)
        H_vals.append(float(np.sum(np.abs(x - 1) * mp_density(x, d / D)) * (x[1] - x[0]) + 1 - D / d))
plt.plot(list(ms), H_vals, "k", label="Marchenko-Pastur")
save("h10_distance_size", "number of kept qubits $m$", r"trace norm of $\sigma-2^{-m}I$")

# 11-13: entropy
new()
ent = [entropy(pool(m, n - m, None, 1)[0], m) for m in ms]
page = [min(m, n - m) * log(2) - 2.0 ** (min(m, n - m) - max(m, n - m)) / 2 for m in ms]
plt.plot(list(ms), ent, "o", label="quench")
plt.plot(list(ms), page, "k", label="Page formula")
save("h11_page_curve", "number of kept qubits $m$", "entropy")
new()
for m in SIZES[1::2]:
    plt.plot(TIMES, [entropy(pool(m, m, r, 1)[0], m) / (m * log(2)) for r in TIMES], label="$m=L=%d$" % m)
save("h12_entropy_time", r"$\lambda^2L/\log n$", r"entropy $/\,(m\log 2)$")


def second_moment(m, L, lam2):
    h = np.arange(m + 1)
    lg = np.array([lgamma(m + 1) - lgamma(i + 1) - lgamma(m - i + 1) for i in h])
    return float(np.exp(lg + L * np.log((1 + np.exp(-2 * lam2 * h)) / 2)).sum())


new()
m = SIZES[-2]
x = np.linspace(0.05, 3, 100)
plt.plot(x, [-log(second_moment(m, m, r * log(2 * m) / m) / 2.0 ** m) for r in x], "k", label="average, exact formula")
for draw in range(3):
    G = rng.standard_normal((m, m))
    plt.plot(TIMES, [-log((spectrum(phases(m, m, r, G), m, m) ** 2).sum() / 4.0 ** m) for r in TIMES], ".",
             label="coupling draw %d" % (draw + 1))
save("h13_renyi2", r"$\lambda^2L/\log n$", "second Rényi entropy")


# 14-16: moments in the window
@functools.lru_cache(maxsize=None)
def tree_weights(k):
    """(r, weight, weight of the pairs at distance two) for every plane tree with k edges"""
    out = []
    for p, s, a, b in trees(k):
        dz = [x_vertices_on_path(a, b, k, i, j) for i, j in itertools.combinations(range(len(s)), 2)]
        dx = [x_vertices_on_path(b, a, k, i, j) for i, j in itertools.combinations(range(len(p)), 2)]
        full = sum(2.0 ** (1 - d) for d in dz + dx)
        near = float(sum(1 for d in dz + dx if d == 1))
        out.append((len(p), full, near))
    return np.array(out)


def limit_moment(k, c, kappa, profile=False):
    r, full, near = tree_weights(k).T
    return float((c ** (r - 1) * np.exp(kappa * (near if profile else full))).sum())


new()
ss = [-1.0, 0.0, 1.0, 2.0]
for s in ss:
    big = [10 ** e for e in range(1, 7)]
    vals = [second_moment(mm, mm, (log(2 * mm) + s) / mm) for mm in (big[:3] if SMALL else big)]
    line, = plt.plot(big[:len(vals)], vals, "o-", label="$s=%g$" % s)
    plt.axhline(2 * np.exp(np.exp(-s) / 2), color=line.get_color(), ls=":")
save("h14_second_moment_convergence", "$m=L$", r"$2^m\,\mathbb{E}\,\mathrm{Tr}\,\sigma^2$", log_y=True, log_x=True)
new()
sg = np.linspace(-0.5, 3, 40)
for k in (2, 3, 4):
    line, = plt.plot(sg, [limit_moment(k, 1.0, np.exp(-s) / 2) for s in sg], label="limit, $k=%d$" % k)
    pts = [0.0, 1.0, 2.0]
    m = SIZES[-2]
    plt.plot(sg, [exact_moment(k, m, m, (log(2 * m) + s) / m) for s in sg], "--", color=line.get_color(),
             label="exact average, $m=L=%d$" % m)
    vals = []
    for s in pts:
        r = (log(2 * m) + s) / log(2 * m)
        vals.append(np.mean([(l ** k).mean() for l in pool(m, m, r)]))
    plt.plot(pts, vals, "o", color=line.get_color())
save("h15_moments_window", r"$s$", "moment (dots: 8 coupling draws)", log_y=True)
new()
for k in (4, 5, 6):
    plt.plot(sg, [limit_moment(k, 1.0, np.exp(-s) / 2, True) / limit_moment(k, 1.0, np.exp(-s) / 2) for s in sg],
             label="$k=%d$" % k)
save("h16_guess_ratio", r"$s$", "variance-profile guess / limit moment")

# 17: the spectrum inside the window, against the limit law
fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, s in zip(axes, (-1.0, 0.0, 1.0)):
    m = M - 1
    lam = np.concatenate(pool(m, m, (log(2 * m) + s) / log(2 * m)))
    ax.hist(lam, bins=48, range=(0, 6), weights=np.full(len(lam), 1 / len(lam) / (6 / 48)), color="0.75",
            label="quench, $m=L=%d$" % m)
    x = np.linspace(0.02, 6, 90 if SMALL else 240)
    ax.plot(x, window_density(x, 1.0, s), "k", lw=1.2, label="limit law in the window")
    ax.plot(x, mp_density(x, 1.0), "C3--", lw=0.9, label="Marchenko-Pastur")
    ax.set_title("$s=%g$" % s, fontsize=12)
    ax.set_ylim(0, 1.6)
axes[2].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "h17_spectrum_window.png"), dpi=170)
plt.close()

# 18-19: edges and level spacing
new()
top = [np.mean([l[-1] for l in pool(m, m)]) for m in SIZES]
bot = [np.mean([l[0] * 4 ** m for l in pool(m, m)]) for m in SIZES]
plt.plot(SIZES, top, "o-", label="largest eigenvalue")
plt.axhline(4, color="k", ls=":", label="edge 4")
NUM["largest"] = list(map(float, top))
NUM["smallest_times_4^m"] = list(map(float, bot))
save("h18_edges", "$m=L$", r"eigenvalue of $2^m\sigma$")
new()
inside, merged = [], []
for _ in range(REPS):
    parts = sectors(phases(M, M, None), M, M)
    for part in parts:
        inside.extend(gap_ratios(np.sqrt(np.sort(part))))
    merged.extend(gap_ratios(np.sqrt(np.sort(np.concatenate(parts)))))
inside, merged = np.array(inside), np.array(merged)
plt.hist(inside, bins=25, range=(0, 1), density=True, color="0.75",
         label="inside one sector, mean %.3f" % inside.mean())
plt.hist(merged, bins=25, range=(0, 1), density=True, histtype="step", color="C0",
         label="both sectors merged, mean %.3f" % merged.mean())
r = np.linspace(0, 1, 200)
plt.plot(r, 27 / 4 * (r + r * r) / (1 + r + r * r) ** 2.5, "k", label="GOE surmise, mean 0.536")
plt.plot(r, 2 / (1 + r) ** 2, "k:", label="independent levels, mean 0.386")
NUM["spacing_ratio_inside"] = float(inside.mean())
NUM["spacing_ratio_merged"] = float(merged.mean())
save("h19_spacing_ratio", "ratio of neighbouring spacings", "density")

# 20-21: fluctuations between draws
dist_sd, ent_sd = [], []
for m in SIZES:
    ls = pool(m, m, None, 3 if SMALL else 30)
    dist_sd.append(np.std([distance(l) for l in ls]))
    ent_sd.append(np.std([entropy(l, m) for l in ls]))
new()
plt.plot(SIZES, dist_sd, "o-", label="trace norm")
plt.plot(SIZES, dist_sd[0] * 2.0 ** (SIZES[0] - np.array(SIZES, float)), "k:", label="$2^{-m}$")
save("h20_fluct_distance", "$m=L$", "standard deviation between draws", log_y=True)
new()
plt.plot(SIZES, ent_sd, "o-", label="entropy")
plt.plot(SIZES, ent_sd[0] * 2.0 ** (SIZES[0] - np.array(SIZES, float)), "k:", label="$2^{-m}$")
save("h21_fluct_entropy", "$m=L$", "standard deviation between draws", log_y=True)

# 22-23: other couplings
m = M - 1
new()
for name, G in (("random couplings", rng.standard_normal((m, m))), ("equal couplings", np.ones((m, m)))):
    lam = spectrum(phases(m, m, 3.0, G), m, m)
    plt.plot(np.arange(len(lam)) / len(lam), lam[::-1], label=name)
plt.yscale("symlog", linthresh=1)
save("h22_equal_couplings", r"index $/\,2^m$", r"eigenvalue of $2^m\sigma$")
new()
rng23 = np.random.default_rng(23)        # own stream, so this figure can be redrawn alone
for deg in (1, 2, 3, m):
    ls = []
    for _ in range(REPS):
        mask = np.zeros((m, m))
        for i in range(m):
            mask[i, rng23.choice(m, size=min(deg, m), replace=False)] = 1
        phi = half_cube(m) @ (mask * rng23.uniform(0, 2 * pi, (m, m))) @ half_cube(m).T
        ls.append(spectrum(phi, m, m))
    lam = np.sort(np.concatenate(ls))
    plt.plot(lam, np.arange(1, len(lam) + 1) / len(lam), label="%d partner%s per qubit" % (min(deg, m), "" if deg == 1 else "s"))
x = np.linspace(0, 6, 500)
plt.plot(x, mp_cdf(x, 1.0), "k--", label="Marchenko-Pastur")
plt.xlim(0, 6)
save("h23_sparse", r"eigenvalue of $2^m\sigma$", "distribution function")

# 24: cost of measuring the purity of a side
new()
mm = np.arange(4, 41)
for s in (0.0, 2.0):
    plt.plot(mm, [2.0 ** m / second_moment(m, m, (log(2 * m) + s) / m) for m in mm], label="$s=%g$" % s)
plt.plot(mm, 2.0 ** mm, "k:", label="$2^m$")
save("h24_purity_cost", "$m=L$", "1 / purity", log_y=True)

# 25: all trees with four edges and their weights
fig, axes = plt.subplots(3, 5, figsize=(10, 6))
for ax in axes.ravel():
    ax.axis("off")
for ax, (p, s, a, b) in zip(axes.ravel(), trees(4)):
    adj = {}
    for l in range(4):
        adj.setdefault(("x", a[l]), set()).add(("z", b[l]))
        adj.setdefault(("z", b[l]), set()).add(("x", a[l]))
    pos, width = {}, [0]

    def place(v, parent, depth):
        kids = [w for w in sorted(adj[v]) if w != parent]
        if not kids:
            pos[v] = (width[0], -depth)
            width[0] += 1
            return
        for w in kids:
            place(w, v, depth + 1)
        pos[v] = (np.mean([pos[w][0] for w in kids]), -depth)

    place(("x", a[0]), None, 0)
    for v, ws in adj.items():
        for w in ws:
            ax.plot([pos[v][0], pos[w][0]], [pos[v][1], pos[w][1]], "k", lw=1, zorder=1)
    for v, (px, py) in pos.items():
        ax.scatter(px, py, s=50, c="k" if v[0] == "x" else "w", edgecolors="k", zorder=2)
    w = sum(2.0 ** (1 - x_vertices_on_path(a, b, 4, i, j)) for i, j in itertools.combinations(range(len(s)), 2)) + \
        sum(2.0 ** (1 - x_vertices_on_path(b, a, 4, i, j)) for i, j in itertools.combinations(range(len(p)), 2))
    ax.set_title("$r=%d$, weight %g" % (len(p), w), fontsize=9)
    ax.margins(0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "h25_all_trees_k4.png"), dpi=170)
plt.close()

with open(os.path.join(OUT, "numbers_half.json"), "w") as f:
    json.dump(NUM, f, indent=1)
print("done", sorted(os.listdir(OUT)).__len__(), "files")
