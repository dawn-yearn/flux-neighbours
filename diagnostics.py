"""A periodic-grid shell estimator and the sparse, three-point cube example."""
import numpy as np
from neighbours import masks, scores


def shell(g, spacing, inner=.8, outer=1.2):
    """Normalised shell integral for a scalar sampled on a uniform 3D torus.

    All lengths must use the same units. The answer has units of volume.
    Circular correlation reuses periodic images. Every physical offset in
    the shell counts separately even if it wraps to an existing FFT index.
    """
    g = np.asarray(g, float)
    if (g.ndim != 3 or g.size == 0 or not np.isfinite(g).all() or
            not 0 <= inner < outer or not spacing > 0):
        raise ValueError("Require finite 3D data, positive spacing and valid radii")
    mean = g.mean()
    if abs(mean) <= 1e-12*np.max(abs(g)):
        raise ValueError("Normalisation requires a well-resolved nonzero mean")
    power = np.abs(np.fft.rfftn(g))**2
    corr = np.fft.irfftn(power, s=g.shape, axes=(0, 1, 2))/g.size
    n = int(np.ceil(outer/spacing))
    idx = np.arange(-n, n+1)
    yz = (idx[:, None]**2+idx[None, :]**2)
    r2min, r2max = (inner/spacing)**2, (outer/spacing)**2
    total = 0.
    for x in idx:
        r2 = yz+x*x
        j, k = np.where((r2 > r2min) & (r2 < r2max))
        total += corr[x % g.shape[0], idx[j] % g.shape[1], idx[k] % g.shape[2]].sum()
    return total*spacing**3/mean**2


def sparse_pair(rng):
    """Return the original paired six-face / parity multipliers, one block."""
    face = masks("six")[rng.integers(6)]
    parity = masks("parity")[rng.integers(2)]
    signs = rng.choice([-1, 1], 4) if rng.integers(4) == 0 else np.zeros(4)
    X = np.full((2, 8), np.sqrt(3)/2)
    X[0, face] += np.sqrt(2)*signs
    X[1, parity] += np.sqrt(2)*signs
    return X


def sparse_expectation(law, baseline, innovation):
    """Integrate every gate and sign for a fixed pair of (8, d) arrays."""
    from itertools import product
    if law not in ("six", "parity"):
        raise ValueError("Use 'six' or 'parity'")
    active = []
    for mask in masks(law):
        for signs in product((-1, 1), repeat=4):
            m = np.zeros(8)
            m[mask] = signs
            active.append(m)
    prob = np.array([.75]+[.25/len(active)]*len(active))
    X = np.sqrt(3)/2+np.sqrt(2)*np.vstack([np.zeros(8), active])
    e = ((baseline+X[:, :, None]*innovation)**2).sum(-1)
    return {k: float(prob@v) for k, v in dict(**scores(e), s=e.var(-1)).items()}


if __name__ == "__main__":
    for name in ("six", "parity"):
        print(name, sparse_expectation(name, np.zeros((8, 1)), np.ones((8, 1))))
