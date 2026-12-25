"""
Python-specific module: lens orders -- a lens's transverse aberrations by order, third, fifth and seventh, fitted to real rays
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
Aberrations by order, from real rays
===============================================================================
Optiland sums the third order surface by surface; nothing in it, or here,
sums the fifth (Buchdahl's recursion). The coefficients of every order are
the Taylor coefficients of the transverse aberration in the pupil and field
coordinates, and real rays give them:

- the rays are aimed at the paraxial entrance pupil (paraxial aiming), so a
  pupil coordinate rho is linear across it; the field H is linear in the
  paraxial field (tan of the angle, or the object height);
- the image plane is put at the paraxial image;
- the meridional fan (pupil y) gives epsilon_y and the sagittal fan (pupil x)
  epsilon_x, each fitted by a polynomial in (rho, H) with the terms its
  symmetry allows, through ``degree``;
- the fit is made over a small part of the pupil and field (``scale``) and
  scaled back: over the whole pupil the higher orders leak into the lower
  ones; near the axis they do not. A second fit at ``check_scale`` gives each
  coefficient's ``spread``, how far it is from settled.

`order_coefficients` reports them under a lens-design program's names, as
transverse measures at full pupil and field: SA3, TCO, TAS, SAG, DIS (third),
SA5, TCO5, OTSA, ECOM, TAS5, DIS5, SAG5, OSSA (fifth), SA7. The Petzval
parts, PTZ and PTZ5, are a split surface by surface, not a fit: the third's is
Optiland's (`third_order_sums`). `third_order_sums` gives Optiland's third
order under the same names (TAS = 3 TAC + TPC, SAG = TAC + TPC), with the
first-order colours, and `stop_shifted` moves the stop on those sums by the
stop-shift equations (`natural_stop`: the shift that removes coma).

`astigmatic_foci` finds the tangential and sagittal foci of a field by real
rays close to its chief ray, where they cross it. It reads the rays as they
leave the last surface before the image: the directions stored at the image
surface are those after it, refracted into whatever medium the image surface
has behind it, which for an image inside glass may not be the glass.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = ["FIFTH", "SEVENTH", "TERMS", "THIRD", "OrderFit", "astigmatic_foci", "natural_stop", "order_coefficients",
           "stop_shifted", "third_order_sums"]

#: Each name's fan and powers: (``"meridional"`` epsilon_y over pupil y, or ``"sagittal"`` epsilon_x over pupil x;
#: the power of rho; the power of H).
TERMS: Dict[str, Tuple[str, int, int]] = {
    "SA3": ("meridional", 3, 0), "TCO": ("meridional", 2, 1), "TAS": ("meridional", 1, 2),
    "SAG": ("sagittal", 1, 2), "DIS": ("meridional", 0, 3),
    "SA5": ("meridional", 5, 0), "TCO5": ("meridional", 4, 1), "OTSA": ("meridional", 3, 2),
    "ECOM": ("meridional", 2, 3), "TAS5": ("meridional", 1, 4), "DIS5": ("meridional", 0, 5),
    "SAG5": ("sagittal", 1, 4), "OSSA": ("sagittal", 3, 2), "SA7": ("meridional", 7, 0)}
THIRD = ("SA3", "TCO", "TAS", "SAG", "DIS")
FIFTH = ("SA5", "TCO5", "OTSA", "ECOM", "TAS5", "DIS5", "SAG5", "OSSA")
SEVENTH = ("SA7",)


@dataclass(frozen=True)
class OrderFit:
    """What `order_coefficients` found.

    Attributes:
        coefficients: Each name's coefficient (lens units, transverse, at full pupil and field).
        spread: Each coefficient's difference between the fits at ``scale`` and ``check_scale``.
        raw: Every fitted coefficient, keyed by (fan, power of rho, power of H).
        residual_rms: The two fans' RMS residuals, over the fitted domain (lens units).
        paraxial_height: The fitted linear term in H, the paraxial image height at full field.
        wavelength_um, scale, check_scale, degree: How it was fitted.
    """

    coefficients: Dict[str, float]
    spread: Dict[str, float]
    raw: Dict[Tuple[str, int, int], float]
    residual_rms: Dict[str, float]
    paraxial_height: float
    wavelength_um: float
    scale: float
    check_scale: float
    degree: int


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=float).ravel()


def _at_paraxial_image(optic: Any, wavelength_um: float) -> Any:
    """A copy of the lens with its last space set to the paraxial image, its rays aimed paraxially."""
    o = copy.deepcopy(optic)
    o.ray_tracer.set_aiming("paraxial")
    y, u = (_arr(a) for a in o.paraxial.marginal_ray())
    if u[-2] == 0.0:
        raise ValueError("the lens is afocal: its image is at infinity")
    k = o.surfaces.num_surfaces - 2
    t_now = float(_arr(o.surfaces.surfaces[k].thickness)[0])
    o.set_thickness(t_now - float(y[-1]) / float(u[-2]), k)
    return o


def _field_to_hy(optic: Any):
    kind = type(optic.fields.require_definition()).__name__
    hmax = float(optic.fields.max_field)
    if hmax <= 0:
        raise ValueError("the lens has no field away from the axis")
    if kind == "AngleField":
        tmax = math.tan(math.radians(hmax))
        return lambda H: np.degrees(np.arctan(H * tmax)) / hmax
    if kind == "ObjectHeightField":
        return lambda H: H
    raise ValueError(f"fields of type {kind!r} are not read: use angles or object heights")


def _nodes(n: int, s: float) -> np.ndarray:
    return s * np.cos(np.pi * (np.arange(n) + 0.5) / n)            # Chebyshev nodes: a well-posed fit


def _fit(o: Any, to_hy, w: float, degree: int, s: float, nodes: int):
    R, H = (a.ravel() for a in np.meshgrid(_nodes(nodes, s), _nodes(nodes, s)))
    hy, zero = to_hy(H), np.zeros_like(R)
    mer = o.trace_generic(zero, hy, zero, R, w)
    sag = o.trace_generic(zero, hy, R, zero, w)
    data = {"meridional": _arr(mer.y), "sagittal": _arr(sag.x)}
    keep = {"meridional": lambda i, j: (i + j) % 2 == 1, "sagittal": lambda i, j: i % 2 == 1 and j % 2 == 0}
    raw, rms = {}, {}
    for fan, v in data.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"some {fan} rays fail inside the fitted part of the pupil and field: lower scale")
        terms = [(i, j) for i in range(degree + 1) for j in range(degree + 1) if keep[fan](i, j) and i + j <= degree]
        A = np.column_stack([(R / s) ** i * (H / s) ** j for i, j in terms])
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        rms[fan] = float(np.sqrt(np.mean((A @ c - v) ** 2)))
        for (i, j), cij in zip(terms, c):
            raw[(fan, i, j)] = float(cij) / s ** (i + j)
    return raw, rms


def order_coefficients(optic: Any, *, wavelength_um: Optional[float] = None, scale: float = 0.35,
                       check_scale: float = 0.5, degree: int = 13, nodes: int = 31) -> OrderFit:
    """The lens's transverse aberration coefficients by order, fitted to real rays (see the module docstring).

    Args:
        wavelength_um: The wavelength; the primary by default.
        scale: The part of the pupil and field fitted (1: all of it).
        check_scale: A second fit's part, for each coefficient's spread.
        degree: The highest total power of rho and H fitted (odd).
        nodes: Pupil and field nodes per axis.

    Raises:
        ValueError: An afocal lens, no field, a field type not read, a scale outside (0, 1], an even degree below
            7, or rays failing inside the fitted part.
    """
    if not (0 < scale <= 1 and 0 < check_scale <= 1):
        raise ValueError(f"scale and check_scale are in (0, 1], got {scale}, {check_scale}")
    if degree < 7 or degree % 2 == 0:
        raise ValueError(f"degree is odd and at least 7 (the seventh order is read), got {degree}")
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    o = _at_paraxial_image(optic, w)
    to_hy = _field_to_hy(o)
    raw, rms = _fit(o, to_hy, w, degree, scale, nodes)
    check, _ = _fit(o, to_hy, w, degree, check_scale, nodes)
    coeffs = {name: raw[key] for name, key in TERMS.items()}
    spread = {name: abs(raw[key] - check[key]) for name, key in TERMS.items()}
    return OrderFit(coeffs, spread, raw, rms, raw[("meridional", 0, 1)], w, scale, check_scale, degree)


def third_order_sums(optic: Any) -> Dict[str, float]:
    """Optiland's third-order sums under a lens-design program's names: SA3 (TSC), TCO (TCC), TAS (3 TAC + TPC),
    SAG (TAC + TPC), PTZ (TPC), DIS (DC); and the first-order colours AXC (TAchC, transverse axial) and LAC
    (TchC, lateral), between the lens's shortest and longest wavelengths."""
    a = optic.aberrations
    s = {k: float(np.sum(_arr(getattr(a, k)()))) for k in ("TSC", "TCC", "TAC", "TPC", "DC", "TAchC", "TchC")}
    return {"SA3": s["TSC"], "TCO": s["TCC"], "TAS": 3 * s["TAC"] + s["TPC"], "SAG": s["TAC"] + s["TPC"],
            "PTZ": s["TPC"], "DIS": s["DC"], "AXC": s["TAchC"], "LAC": s["TchC"]}


def _seidel(sums: Dict[str, float]) -> Tuple[float, float, float, float, float]:
    """The transverse sums as S_I … S_V in one unit: SA3, TCO/3, (TAS − SAG)/2, PTZ, DIS."""
    return sums["SA3"], sums["TCO"] / 3.0, (sums["TAS"] - sums["SAG"]) / 2.0, sums["PTZ"], sums["DIS"]


def natural_stop(sums: Dict[str, float]) -> float:
    """Q = −S_II/S_I: the stop shift that removes coma (and makes the astigmatism's change largest).

    Raises:
        ValueError: No spherical aberration: moving the stop does not change coma.
    """
    s1, s2, *_ = _seidel(sums)
    if s1 == 0.0:
        raise ValueError("no spherical aberration: moving the stop does not change coma")
    return -s2 / s1


def stop_shifted(sums: Dict[str, float], Q: float) -> Dict[str, float]:
    """The third-order sums (`third_order_sums`'s names) with the stop moved by Q.

    Q is the new chief ray's height in the old stop over the marginal ray's, ȳ/y. The stop-shift equations:
    S_II + Q S_I, S_III + 2Q S_II + Q² S_I, S_V + Q(3 S_III + S_IV) + 3Q² S_II + Q³ S_I; lateral colour
    LAC + Q AXC when the colours are given. S_I, S_IV and the axial colour do not change.
    """
    s1, s2, s3, s4, s5 = _seidel(sums)
    n2, n3 = s2 + Q * s1, s3 + 2 * Q * s2 + Q * Q * s1
    n5 = s5 + Q * (3 * s3 + s4) + 3 * Q * Q * s2 + Q ** 3 * s1
    out = dict(sums)
    out.update(TCO=3 * n2, TAS=3 * n3 + s4, SAG=n3 + s4, DIS=n5)
    if "AXC" in sums and "LAC" in sums:
        out["LAC"] = sums["LAC"] + Q * sums["AXC"]
    return out


def astigmatic_foci(optic: Any, field: float, *, wavelength_um: Optional[float] = None,
                    delta: float = 1e-3) -> Tuple[float, float]:
    """The tangential and sagittal foci of one field, by real rays close to its chief ray (Coddington's foci).

    Two rays either side of the chief ray in the pupil, tangentially and then sagittally, are traced; where each
    pair crosses (its closest approach) is the focus. The rays are read as they leave the last surface before the
    image.

    Args:
        field: The field, a fraction of the lens's largest, linear in the paraxial field (tan of the angle, or the
            object height), as in `order_coefficients`.
        delta: The rays' offset in the pupil (a fraction of its radius); much smaller is ill-conditioned.

    Returns:
        (tangential, sagittal): each focus's axial distance from the image surface (negative: in front of it).
    """
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    if not 0 < delta < 1:
        raise ValueError(f"delta is in (0, 1), got {delta}")
    o = copy.deepcopy(optic)
    o.ray_tracer.set_aiming("paraxial")
    hy = float(_field_to_hy(o)(np.array([field]))[0])
    px = np.array([0.0, 0.0, 0.0, delta, -delta])
    py = np.array([0.0, delta, -delta, 0.0, 0.0])
    o.trace_generic(np.zeros(5), np.full(5, hy), px, py, w)
    sg = o.surface_group
    p = np.stack([_arr(getattr(sg, c)[-2, :]) for c in "xyz"], 1)
    v = np.stack([_arr(getattr(sg, c)[-2, :]) for c in "LMN"], 1)
    z_image = float(_arr(sg.z[-1, :])[0])
    if not np.all(np.isfinite(p)):
        raise ValueError("a ray near the chief ray fails")
    foci = []
    for i, j in ((1, 2), (3, 4)):
        w0 = p[i] - p[j]
        a, b, c = v[i] @ v[i], v[i] @ v[j], v[j] @ v[j]
        d, e = v[i] @ w0, v[j] @ w0
        t = (b * e - c * d) / (a * c - b * b)
        foci.append(float((p[i] + t * v[i])[2]) - z_image)
    return foci[0], foci[1]
