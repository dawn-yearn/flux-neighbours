# Same energy flux, different neighbours

[Technical note (PDF)](report/note.pdf) · [Proof source](report/note.tex) · [Velocity fields](neighbours.py) · [Spatial tests](diagnostics.py) · [Verification](verify.py)

Can a reconstruction get every local velocity law and even the **entire energy flux map** right while putting strong fluctuations beside the wrong neighbours? Yes. Here are two explicit incompressible velocity ensembles and a test that tells them apart.

![Four neighbouring active pairs versus none, with coincident sharp-filter flux profiles](figures/overview.png)

Both ensembles activate four of eight cells. The **face** law fills one square. The **parity** law places the four centres at the vertices of a regular tetrahedron. A common large-scale shear interacts with compact curls inside the active cells. The same packets that change neighbours produce a strictly positive mean energy transfer.

## Run the test

Python 3.10+ and NumPy suffice for the field and all checks. Matplotlib is only used for figures. [Requirements](requirements.txt) lists both. No external data, training, or network access is needed to run the examples.

```sh
python neighbours.py
python verify.py
python diagnostics.py
python figures.py
```

Expected results for the main pair, with unit parent pitch and unit mark amplitude

| Check | Face | Parity |
| --- | ---: | ---: |
| Signed states, all enumerated | 64 | 32 |
| Active cells | 4 | 4 |
| Active face-sharing pairs inside one cube | 4 | 0 |
| Contrast $I$ on unit activity | 1/4 | 0 |
| Contrast $J$ on unit activity | 1/4 | −3/4 |
| Mean sharp-filter flux | 7.85048822 × 10⁻⁷ | 7.85048822 × 10⁻⁷ |
| Residual energy shell integral, in parent volumes | 8 | 0 |

The shell counts ordered neighbours including periodic images. The internal count only uses unordered pairs in one cube. The factor of two between these rows follows from the normalisation in the [proof](report/note.pdf).

## What agrees

- Each velocity field is twice continuously differentiable and exactly divergence-free. A common uniform phase and Haar orthogonal frame give homogeneous, isotropic **ensembles**.
- Under the same pose, the resolved field and scalar SGS flux agree pointwise for the spherical sharp cutoff $|k|\leq\pi$. The transfer is cubic in velocity. Removing all active packets makes it zero.
- Given the spectrally resolved field, the laws match on every fixed patch of diameter below 0.9. All joint velocity moments through degree three match globally, including repeated points.
- For the unit grid carried with the random pose, child averages restrict exactly to their parents. Given that grid and the coarse averages, the entire 24-component child law agrees at every parent. This claim does not condition on an unrelated fixed laboratory array of unit box averages.

## Try a spatial diagnostic

For a sample of eight neighbouring parents, order both parents and children as 000, 001, 010, 011, 100, 101, 110, 111. Use the same reference predictor in both arms. The example subtracts the child averages of the known resolved shear.

```python
import numpy as np
from neighbours import sample, octets, activity, scores, field, frame

rng = np.random.default_rng(71)
reference = octets(np.zeros(8))
pose = frame(rng)
for law in ("face", "parity"):
    marks = sample(law, rng)
    children = octets(marks)                   # (8 parents, 8 children, 3 components)
    e = activity(children, reference)
    print(law, scores(e / (2 * (512 * 0.05**3 / 1575)**2)))
    u, U, w, q = field(np.zeros((10, 3)), marks, pose)
```

For your own fields, use `scores(e)` on the raw residual energies or divide by a **common** prespecified scale. Report the three pair products, the contrasts and the total activity. The normalisation above is specific to the analytic child averages. For periodic, uniformly sampled scalar volumes, use `diagnostics.shell(g, spacing, inner, outer)`. The FFT routine counts each physical displacement in the shell even when several wrap to the same lattice index. Use a grid matching the period, without duplicating the endpoint. A rotated sample is periodic on its rotated cell.

![Velocity streamlines, signed residual production, and the shell that selects face neighbours](figures/diagnostics.png)

The shell works on $g=|u-U|^2$ or on the unfiltered residual stress production $q=-\nabla U:(w\otimes w)$ with $w=u-U$. The latter shares the **mean** of the conventional sharp-filter flux but differs locally. A closure that returns only scalar sharp flux cannot supply these hidden observables. For a stress-only closure, compare quantities actually returned by the model and their consistently filtered reference counterparts.

## Two variants worth keeping separate

1. **Minimal cube and sparse multipliers.** All six faces are allowed. `diagnostics.sparse_pair` couples the same signed multiplier multiset on each draw. `sparse_expectation` integrates every gate and sign for arbitrary fixed local vectors. With zero baseline and unit scalar innovation, the mean spatial variance is exactly 29/32 in both laws. The proof covers unequal vector energies too.
2. **Flux-preserving fields.** Only faces with normals along the second or third body axis are allowed. This cancels an otherwise visible stress mode. The verification includes the excluded faces as a negative control.

## Reproduction and limits

[Verification](verify.py) checks integer moment tensors, restriction, analytic child averages against half-cell integration, Fourier coefficients at two quadrature orders, a rotated divergence probe, the sparse identities and a sampled FFT test. The finite differences and quadratures are numerical checks. The note proves the exact identities. Tested with Python 3.13.11, NumPy 2.4.1 and Matplotlib 3.10.8.

To rebuild the note with a local LaTeX installation, regenerate the figures first, then run the following from the repository root.

```sh
cd report
pdflatex -interaction=nonstopmode -halt-on-error note.tex
pdflatex -interaction=nonstopmode -halt-on-error note.tex
```

This is a kinematic calibration case. Each draw uses a single resolved shear and a velocity plane with three-dimensional spatial variation. Neither ensemble is a DNS reference. The numbers above are exact targets for testing an evaluator on these synthetic fields only. They do not establish a failure rate for a trained model, a cascade law, or agreement of all SGS stress components.

For context see [Aluie & Eyink on sharp spectral flux](https://arxiv.org/abs/0909.2451), [Greiner, Eggers & Lipa on cascade statistics](https://arxiv.org/abs/chao-dyn/9804024) and [Chevillard et al. on wavelet correlations](https://doi.org/10.1103/PhysRevLett.95.200203).
