"""Run from any directory with Python 3.10+ and NumPy. No data or network."""
from itertools import product
from fractions import Fraction
import numpy as np
from numpy.testing import assert_allclose as close, assert_array_equal as equal
from neighbours import (A, PHI, BITS, PAIRS, masks, activity, scores, packet,
                        constants, octets, frame, field, sharp_flux)


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def atoms(law):
    rows = []
    for mask in masks(law):
        for signs in product((-1, 1), repeat=4):
            m = np.zeros(8, dtype=int)
            m[mask] = signs
            rows.append(m)
    return np.array(rows)


def exact():
    for law in ("face", "six", "parity"):
        m = atoms(law)
        n = len(m)
        for j in (-1, 0, 1):
            equal((m == j).sum(0), np.full(8, n//(4 if j else 2)))
        equal(m.sum(0), np.zeros(8))
        equal(m.T @ m, n//2*np.eye(8))
        equal(np.einsum("ni,nj,nk->ijk", m, m, m), np.zeros((8,)*3))
        e = m*m
        equal(e.sum(1), np.full(n, 4))
        parity = law == "parity"
        counts = np.array([(e[:, :, None]*e[:, None, :])[:, p].sum(1)
                           for p in PAIRS]).T
        target = [0, 6, 0] if parity else [4, 2, 0]
        equal(counts, np.tile(target, (n, 1)))
        fine = np.stack([octets(x) for x in m])
        ref = octets(np.zeros(8))
        close(fine.mean(2), np.broadcast_to(ref.mean(1), (n, 8, 3)), atol=1e-15)
        close(activity(fine, ref)/(2*(512*A**3/1575)**2), e, atol=3e-12)
        close(scores(e)["I"], 0 if parity else .25)
        close(scores(e)["J"], -.75 if parity else .25)
        # Original sparse three-point variant. Exact joint inclusion probabilities.
        if law != "face":
            for h, p in enumerate(PAIRS, 1):
                expected = (Fraction(int(h == 2), 8) if parity
                            else Fraction(3-h, 24))
                for v in (e.T @ e)[p]:
                    require(Fraction(int(v), 4*n) == expected, "sparse joint gate")
        print(f"{law:6}  {n:2} signed states  pairs {target}  exact moments OK")


def rule(n, lo=-1., hi=1.):
    t, w = np.polynomial.legendre.leggauss(n)
    return (lo+hi+(hi-lo)*t)/2, w*(hi-lo)/2


def tensor(rules):
    grid, weights = zip(*rules)
    x = np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 3)
    w = np.einsum("i,j,k->ijk", *weights).ravel()
    return x, w


def quadrature(order):
    # Integrate the actual packets without invoking the marginal identities.
    k = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    t, weights = tensor([rule(order)]*3)
    weights *= A**3
    D, mean = constants()
    coeff = []
    for i in BITS:
        x = i+A*t
        v = packet(t, 2*i[0]-1)
        U = np.sin(np.pi*x[:, 0]+PHI)
        q = -np.pi*np.cos(np.pi*x[:, 0]+PHI)*v[:, 0]*v[:, 1]
        close(weights @ q, 2*mean, atol=1e-17, rtol=1e-11)
        basis = np.exp(-1j*np.pi*(k @ x.T))*weights/8
        close(basis @ v, 0, atol=1e-17)
        close(basis @ (U*v[:, 0]), 0, atol=1e-17)
        coeff.append(basis @ (v[:, 0]*v[:, 1]))
    target = -D/2*np.abs(k[:, 0])
    err = np.max(np.abs(np.vstack([masks(law) @ coeff - target
                                   for law in ("face", "parity")])))
    require(err < 1e-16, "sharp cross stress")
    require(np.max(np.abs(masks("six") @ coeff - target)) > D/3,
            "negative control: the two extra faces must fail")
    for j, bits in enumerate(BITS):
        x, w = tensor([rule(10, b-1, b) for b in bits])
        for s in (-1, 1):
            avg = 8*A**3*(w @ packet(x, s))
            close(avg, (octets(np.ones(8))-octets(np.zeros(8)))[0, j],
                  atol=2e-16)
    print(f"Gauss {order:2}^3  maximum absolute stress coefficient error {err:.2e}")


def shell():
    diameter = 2*A*np.sqrt(3)
    require(diameter < .8 < 1-diameter and 1+diameter < 1.2 < np.sqrt(2)-diameter,
            "shell margins")
    # Count translated copies explicitly. A shortest torus distance loses half.
    shifts = 2*np.array(list(product((-1, 0, 1), repeat=3)))
    for law in ("face", "parity"):
        for m in masks(law):
            active = BITS[m]
            d = active[:, None, None]-active[None, :, None]-shifts
            pairs = np.count_nonzero(np.sum(d*d, axis=-1) == 1)
            require(pairs*8/16 == (8 if law == "face" else 0), "shell")
        print(law, "normalized shell integral", pairs*8/16)


def lab():
    rng = np.random.default_rng(171)
    pose = frame(rng)
    R, shift = pose
    close(R.T@R, np.eye(3), atol=2e-15)
    m = atoms("face")[0]
    points = (BITS[m != 0][0]+A*rng.uniform(-.7, .7, (96, 3))-shift)@R.T
    u, U, w, q = field(points, m, pose)
    close(u, U+w, atol=2e-15)
    body = points @ R + shift
    close(field(body, m)[0] @ R.T, u, atol=1e-14)
    close(sharp_flux(points, pose), sharp_flux(body), atol=1e-15)
    require(np.abs(q).max() > 1e-5, "nontrivial probe")
    h = 2e-6
    div = sum((field(points+h*d, m, pose)[0][:, j] -
               field(points-h*d, m, pose)[0][:, j])/(2*h)
              for j, d in enumerate(np.eye(3)))
    require(np.max(np.abs(div)) < 2e-6, "divergence check")
    print(f"rotated finite-difference max |div| {np.max(np.abs(div)):.2e}")


def estimators():
    from diagnostics import shell, sparse_expectation, sparse_pair
    rng = np.random.default_rng(52)
    for _ in range(32):
        x, y = sparse_pair(rng)
        equal(np.sort(x), np.sort(y))
    b, v = rng.normal(size=(2, 8, 24))
    left, right = (sparse_expectation(name, b, v) for name in ("six", "parity"))
    C = scores((v*v).sum(-1))
    expected = [C["F"]/4, (C["F"]+C["E"])/2, (C["E"]-C["F"])/8]
    close([left[k]-right[k] for k in ("I", "J", "s")], expected, atol=1e-10)
    # A lattice of sampled finite-size packets. Equal energy by reflection.
    # Integration is exact for the ratio because the shell includes whole supports.
    n = 96
    grid = np.arange(n)*2/n
    ids = np.flatnonzero(np.abs(grid-np.round(grid)) < A)
    pos = np.stack(np.meshgrid(*([grid[ids]]*3), indexing="ij"), -1)
    inside = np.ix_(ids, ids, ids)
    for law, target in (("face", 8), ("parity", 0)):
        _, _, w, q = field(pos, atoms(law)[0])
        for values in ((w*w).sum(-1), q):
            g = np.zeros((n, n, n))
            g[inside] = values
            close(shell(g, 2/n), target, atol=2e-10)
    print("Sparse three-point identities and sampled FFT checks OK")


if __name__ == "__main__":
    exact()
    quadrature(14)
    quadrature(22)
    shell()
    lab()
    estimators()
    print("PASS   common mean sharp flux %.12g" % constants()[1])
