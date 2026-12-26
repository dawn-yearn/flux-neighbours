"""Two smooth velocity ensembles. Length unit: parent pitch. Period: two."""
from itertools import product
import numpy as np

BITS = np.array(list(product((0, 1), repeat=3)))
A = 0.05
PHI = np.pi / 4
DIST = np.abs(BITS[:, None] - BITS).sum(-1)
PAIRS = [np.triu(DIST == h, 1) for h in (1, 2, 3)]


def masks(law):
    """Rows are equiprobable. Only 'face' and 'parity' guarantee the flux map."""
    if law == "parity":
        return np.array([BITS.sum(1) % 2 == j for j in (0, 1)])
    axes = {"face": (1, 2), "six": (0, 1, 2)}[law]
    return np.array([BITS[:, i] == j for i in axes for j in (0, 1)])


def sample(law, rng):
    rows = masks(law)
    return rows[rng.integers(len(rows))] * rng.choice([-1, 1], 8)


def frame(rng):
    """Body-to-laboratory Haar orthogonal matrix and uniform body shift."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r)), rng.uniform(0, 2, 3)


def bump(t):
    b = np.maximum(1 - t*t, 0)
    return b**4, -8*t*b**3


def packet(xyz, s):
    """Local dimensionless curl (psi_Y, -psi_X, 0)."""
    x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
    f, fx = bump(x)
    g, gy = bump(y)
    h = z * bump(z)[0]
    b = 1 + s*x*y
    return np.stack([f*(gy*b + s*x*g)*h, -g*(fx*b + s*y*f)*h,
                     np.zeros_like(z)], axis=-1)


def field(points, marks, pose=None):
    """Return u, resolved U, residual w and unfiltered production q at (...,3)."""
    R, shift = (np.eye(3), np.zeros(3)) if pose is None else pose
    r = np.asarray(points) @ R + shift
    i = np.floor(r + .5).astype(int)
    idx = (i % 2) @ np.array([4, 2, 1])
    w = packet((r-i)/A, 2*(i[..., 0] % 2)-1) * np.asarray(marks)[idx, None]
    U = np.zeros_like(w)
    phase = np.pi*r[..., 0] + PHI
    U[..., 1] = np.sin(phase)
    q = -np.pi*np.cos(phase)*w[..., 0]*w[..., 1]
    return (U+w) @ R.T, U @ R.T, w @ R.T, q


def octets(marks):
    """Exact body-frame cube averages. Axes: parent, child, component."""
    signs = BITS*2-1
    c = 512*A**3/1575
    v = c * signs[:, 2, None] * np.column_stack(
        [-signs[:, 1], signs[:, 0], np.zeros(8)])
    fine = np.asarray(marks)[:, None, None]*v
    fine[:, :, 1] += ((1-2*BITS[:, 0, None])*BITS[None, :, 0]
                     * (2*np.sqrt(2)/np.pi))
    return fine


def activity(children, reference=None):
    """Mean squared child residual per parent, arrays (...,8,8,3)."""
    children = np.asarray(children, float)
    if children.shape[-3:] != (8, 8, 3):
        raise ValueError("Expected (...,8 parents,8 children,3 components)")
    if reference is None:
        reference = children.mean(-2, keepdims=True)
    return ((children-reference)**2).sum(-1).mean(-1)


def scores(e):
    """Pair products F,E,O and two diagonal-free contrasts. No per-draw scaling."""
    e = np.asarray(e, float)
    if e.shape[-1:] != (8,):
        raise ValueError("Last axis must use the eight BITS positions")
    pairs = e[..., :, None]*e[..., None, :]
    f, edge, o = (pairs[..., m].mean(-1) for m in PAIRS)
    return dict(F=f, E=edge, O=o, I=.75*(f-o), J=1.5*(f-edge))


def constants(order=32):
    """One-dimensional quadrature for D and the sharp flux mean."""
    t, wt = np.polynomial.legendre.leggauss(order)
    b = wt*bump(t)[0]**2
    D = A**3/2 * b.sum() * (b @ (t*t)) * (b @ np.cos(np.pi*A*t))
    return D, np.pi*D*np.cos(PHI)/2


def sharp_flux(points, pose=None):
    """Analytic conventional SGS flux. Valid for 'face' and 'parity' only."""
    R, shift = (np.eye(3), np.zeros(3)) if pose is None else pose
    theta = np.pi*(np.asarray(points) @ R + shift)[..., 0]
    return np.pi*constants()[0]*np.cos(theta+PHI)*np.cos(theta)


if __name__ == "__main__":
    rng = np.random.default_rng(71)
    for name in ("face", "parity"):
        marks = sample(name, rng)
        e = activity(octets(marks), octets(np.zeros(8)))
        print(name, "active centres", BITS[marks != 0].tolist())
        print({k: round(float(v), 6) for k, v in scores(e/(2*(512*A**3/1575)**2)).items()})
    print("Common mean flux %.12g" % constants()[1])
