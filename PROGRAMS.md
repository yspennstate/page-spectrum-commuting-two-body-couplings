# The Page spectrum from commuting two-body couplings

Paper, figures and programs. Author: Yitzchak Shmalo.

Qubits start in the state |+> each, evolve under a sum of commuting Z_i Z_j terms with independent Gaussian
couplings, and are split into two halves. The paper finds the limit of the spectrum of the reduced state of a
half: the Marchenko-Pastur law once the time is somewhat larger than sqrt(log n), and in the window where the
change happens a different law, given through sums over plane trees and a matrix with a variance profile.

| File | Contents |
|---|---|
| `page-spectrum-commuting-two-body-couplings.pdf`, `page-spectrum-commuting-two-body-couplings.tex`, `figures/` | the paper |
| `check_atom.py` | the mass of the limit law at zero |
| `check_half.py` | the two counting lemmas by enumeration, and late-time moments at small sizes |
| `check_m.py` | the example moments and the convergence of the second moment |
| `check_vp.py` | the variance-profile theorem against the tree sums up to k = 5 |
| `check_sectors.py` | the two symmetry sectors and the exact finite-size moments |
| `check_flip.py` | the magnetization insertions |
| `window_law.py` | solves the two equations on a grid and gives the limit law in the window |
| `figures_half.py` | draws the figures |

The programs need Python 3 with NumPy and Matplotlib. To redraw the figures:

    python figures_half.py figures

The full run uses about 2 GB of memory; `--small` gives a quick test. No proof depends on the programs.
