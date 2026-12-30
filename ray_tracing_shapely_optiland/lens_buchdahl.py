"""
Python-specific module: lens Buchdahl -- fifth-order (and seventh-order spherical) aberration coefficients surface by surface, from real rays
Copyright 2026 ray-tracing-shapely authors and contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

===============================================================================
Buchdahl's coefficients surface by surface
===============================================================================
Buchdahl's fifth-order coefficients (as Rimmer arranged them) are the Taylor
coefficients of the transverse ray aberration in the normalised pupil rho
and field eta, divided by mu = -1/(2 n'u'):

    eps_y = mu [B cos(t) rho^3 + ... + B5 cos(t) rho^5 + (F1 + F2 cos 2t) rho^4 eta
               + (M1 + M2 + M3 cos^2 t) cos(t) rho^3 eta^2 + (N1 + N2 cos^2 t) rho^2 eta^3
               + (5 C5 + P5) cos(t) rho eta^4 + E5 eta^5 + B7 cos(t) rho^7]
    eps_x = mu [... + B5 sin(t) rho^5 + (M2 + M3 cos^2 t) sin(t) rho^3 eta^2
               + (C5 + P5) sin(t) rho eta^4 + ...]

A surface's coefficient is what it adds to the sum, and that includes what
it induces because the beam reaching it is already aberrated. So the sum
through surface k is the expansion of the real rays in the space after k,
measured at that space's paraxial image and scaled by -2 n_k u_k; the
surface's own row is that sum less the sum through k - 1. `buchdahl_table`
fits it that way:

- the rays are aimed at the paraxial entrance pupil (paraxial aiming), so rho
  is linear across it; eta is linear in the paraxial field (tan of the angle,
  or the object height), as in `lens_orders`;
- one meridional and one sagittal grid of rays is traced, and each space's
  transverse aberration is read from the rays leaving its surface. In the
  scaled form -2 n u eps = -2 n [u (y + (z_v - z) M/N) - y_par M/N], with y_par
  the paraxial marginal height at the surface, no division by u is needed, so
  an afocal space (u = 0) is read in angle;
- each fan is fitted by a polynomial in (rho, eta) with the terms its
  symmetry allows, over a small part of the pupil and field (``scale``),
  as `lens_orders` does; a second fit at ``check_scale`` gives each term's
  spread.

The names are Kidger's: SA3 = B, COMA3 = F, AST3 = C, PETZ3 = Pi, DIST3 = E
(the Seidel S1 ... S5 with their signs reversed), and SA5 = B5, COMA5 =
F1 + F2, LCOMA = N1 + N2, AST5 = C5, PETZ5 = P5, SOBSA = M2, TOBSA =
M1 + M2 + M3, DIST5 = E5, SA7 = B7. They are wavefront-like coefficients:
`transverse` multiplies them by mu to give the transverse aberrations at full
pupil and field (coma by 3 at third order, as the expansion has it).

Mirrors are read with the sign convention of the Seidel sums: the index
changes sign at each reflection (n' = -n), while u, the rays' lateral
positions and their slopes M/N stay in the fixed axis (dy/dz, with z the
lens's axis however the light runs). n'u' and the Lagrange invariant then
carry through a reflection, so the third-order rows are the Seidel rows of
a system with mirrors with their signs reversed. Tilted or decentred
surfaces are refused.
===============================================================================
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .lens_orders import _field_to_hy, _nodes
from .lens_section import _is_mirror

__all__ = ["NAMES", "THIRD", "FIFTH", "BuchdahlTable", "buchdahl_table", "transverse"]

THIRD = ("SA3", "COMA3", "AST3", "PETZ3", "DIST3")
FIFTH = ("SA5", "COMA5", "LCOMA", "AST5", "PETZ5", "SOBSA", "TOBSA", "DIST5", "SA7")
NAMES = THIRD + FIFTH

#: Each name's multiplier from coefficient to transverse aberration, over mu.
_TRANSVERSE = {"COMA3": 3.0}


@dataclass(frozen=True)
class BuchdahlTable:
    """What `buchdahl_table` found.

    Attributes:
        surfaces: The surface indices of the rows (each surface between the object and the image).
        rows: Each surface's coefficients, by name (``NAMES``).
        totals: The sums over the surfaces, by name.
        spread: Each total's difference between the fits at ``scale`` and ``check_scale``; per-surface spreads
            are in ``row_spread``.
        row_spread: Each surface's spreads, by name.
        mu: -1/(2 n'u') in the image space, from the paraxial marginal ray (n' negative after an odd number of
            reflections).
        wavelength_um, scale, check_scale, degree: How it was fitted.
    """

    surfaces: Tuple[int, ...]
    rows: Tuple[Dict[str, float], ...]
    totals: Dict[str, float]
    spread: Dict[str, float]
    row_spread: Tuple[Dict[str, float], ...]
    mu: float
    wavelength_um: float
    scale: float
    check_scale: float
    degree: int


def _grid(o: Any, rows: int) -> np.ndarray:
    return np.asarray(o, dtype=float).reshape(rows, -1)


def _fit(v: np.ndarray, R: np.ndarray, H: np.ndarray, s: float, degree: int, sagittal: bool) -> Dict[Tuple[int, int], float]:
    if sagittal:
        keep = lambda i, j: i % 2 == 1 and j % 2 == 0          # noqa: E731
    else:
        keep = lambda i, j: (i + j) % 2 == 1                    # noqa: E731
    terms = [(i, j) for i in range(degree + 1) for j in range(degree + 1) if keep(i, j) and i + j <= degree]
    A = np.column_stack([(R / s) ** i * (H / s) ** j for i, j in terms])
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return {(i, j): float(cij) / s ** (i + j) for (i, j), cij in zip(terms, c)}


def _named(m: Dict[Tuple[int, int], float], g: Dict[Tuple[int, int], float]) -> np.ndarray:
    tas5, sag5 = m[(1, 4)], g[(1, 4)]
    ast5 = (tas5 - sag5) / 4.0
    tas3, sag3 = m[(1, 2)], g[(1, 2)]
    ast3 = (tas3 - sag3) / 2.0
    return np.array([m[(3, 0)], m[(2, 1)] / 3.0, ast3, sag3 - ast3, m[(0, 3)],
                     m[(5, 0)], m[(4, 1)], m[(2, 3)], ast5, sag5 - ast5, g[(3, 2)], m[(3, 2)], m[(0, 5)],
                     m[(7, 0)]])


def _cumulative(o: Any, to_hy, w: float, degree: int, s: float, nodes: int) -> np.ndarray:
    """The scaled expansion through each surface: shape (surfaces, names)."""
    S = o.surfaces
    ns = S.num_surfaces
    R, H = (a.ravel() for a in np.meshgrid(_nodes(nodes, s), _nodes(nodes, s)))
    hy, zero = to_hy(H), np.zeros_like(R)
    y_par, u_par = (np.asarray(a, dtype=float).ravel() for a in o.paraxial.marginal_ray())
    n_after = _signed_indices(o, w)
    zv = np.asarray(S.positions, dtype=float).ravel()
    fans = {}
    for name, px, py in (("m", zero, R), ("s", R, zero)):
        o.trace_generic(zero, hy, px, py, w)
        fans[name] = {a: _grid(getattr(S, a), ns) for a in "xyzLMN"}
    out = np.zeros((ns, len(NAMES)))
    for k in range(1, ns - 1):
        n, u, yp = float(n_after[k]), float(u_par[k]), float(y_par[k])
        fit = {}
        for name, f in fans.items():
            lat, dirn = (f["y"], f["M"]) if name == "m" else (f["x"], f["L"])
            v = -2.0 * n * (u * (lat[k] + (zv[k] - f["z"][k]) * dirn[k] / f["N"][k]) - yp * dirn[k] / f["N"][k])
            if not np.all(np.isfinite(v)):
                raise ValueError(f"some rays fail at surface {k} inside the fitted part of the pupil and field: "
                                 "lower scale")
            fit[name] = _fit(v, R, H, s, degree, name == "s")
        out[k] = _named(fit["m"], fit["s"])
    return out


def _signed_indices(o: Any, w: float) -> np.ndarray:
    """The index after each surface, its sign changed at each reflection (the Seidel sums' convention)."""
    n = np.asarray(o.surfaces.n(w), dtype=float).ravel().copy()
    sign = 1.0
    for k in range(o.surfaces.num_surfaces):
        if _is_mirror(o.surfaces[k]):
            sign = -sign
        n[k] = sign * abs(n[k])
    return n


def _check_centred(optic: Any) -> None:
    """Raise ValueError at the first decentred or tilted surface."""
    S = optic.surfaces
    for k in range(1, S.num_surfaces - 1):
        cs = S[k].geometry.cs
        moved = [abs(float(np.ravel(getattr(cs, a))[0])) for a in ("x", "y", "rx", "ry", "rz")]
        if any(m > 0 for m in moved):
            raise ValueError(f"surface {k} is decentred or tilted: only centred systems are read")


def _prepared(optic: Any) -> Any:
    _check_centred(optic)
    o = copy.deepcopy(optic)
    o.ray_tracer.set_aiming("paraxial")
    return o


def buchdahl_table(optic: Any, *, wavelength_um: Optional[float] = None, scale: float = 0.35,
                   check_scale: float = 0.5, degree: int = 13, nodes: int = 31) -> BuchdahlTable:
    """Third- and fifth-order coefficients and seventh-order spherical aberration, surface by surface, from real
    rays (see the module docstring).

    Args:
        wavelength_um: The wavelength; the primary by default.
        scale: The part of the pupil and field fitted (1: all of it).
        check_scale: A second fit's part, for each coefficient's spread.
        degree: The highest total power of rho and eta fitted (odd, at least 7).
        nodes: Pupil and field nodes per axis.

    Raises:
        ValueError: A decentred or tilted surface, no field, a field type not read, an afocal image
            space, a scale outside (0, 1], an even degree or one below 7, or rays failing inside the fitted part.
    """
    if not (0 < scale <= 1 and 0 < check_scale <= 1):
        raise ValueError(f"scale and check_scale are in (0, 1], got {scale}, {check_scale}")
    if degree < 7 or degree % 2 == 0:
        raise ValueError(f"degree is odd and at least 7 (the seventh order is read), got {degree}")
    o = _prepared(optic)
    w = float(o.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    to_hy = _field_to_hy(o)
    y_par, u_par = (np.asarray(a, dtype=float).ravel() for a in o.paraxial.marginal_ray())
    ns = o.surfaces.num_surfaces
    n_img = float(_signed_indices(o, w)[ns - 2])
    nu = n_img * float(u_par[ns - 2])
    if nu == 0.0:
        raise ValueError("the image space is afocal: mu = -1/(2 n'u') is not defined")
    a = _cumulative(o, to_hy, w, degree, scale, nodes)
    b = _cumulative(o, to_hy, w, degree, check_scale, nodes)
    da, db = np.diff(a[:-1], axis=0), np.diff(b[:-1], axis=0)
    surfaces = tuple(range(1, ns - 1))
    rows = tuple({nm: float(v) for nm, v in zip(NAMES, r)} for r in da)
    row_spread = tuple({nm: float(abs(v)) for nm, v in zip(NAMES, r)} for r in (da - db))
    totals = {nm: float(v) for nm, v in zip(NAMES, a[ns - 2])}
    spread = {nm: float(abs(v)) for nm, v in zip(NAMES, a[ns - 2] - b[ns - 2])}
    return BuchdahlTable(surfaces, rows, totals, spread, row_spread, -1.0 / (2.0 * nu), w, scale, check_scale,
                         degree)


def transverse(coefficients: Dict[str, float], mu: float) -> Dict[str, float]:
    """The coefficients as transverse aberrations at full pupil and field: mu times each (3 mu for COMA3), as a
    lens-design program's summary prints them. AST5 and PETZ5 stay as C5 and P5 times mu."""
    return {nm: mu * _TRANSVERSE.get(nm, 1.0) * float(v) for nm, v in coefficients.items()}
