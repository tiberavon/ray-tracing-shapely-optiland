"""
Python-specific module: lens_colour -- where each colour focuses, from real rays: paraxial foci, best foci and zonal foci (spherochromatism)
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
Secondary spectrum from real rays (Kidger, Intermediate, ch. 5)
===============================================================================
A lens's secondary spectrum is where its middle wavelength focuses against
the two ends of the band. A designer seldom leaves an apochromat's colour
corrected paraxially: primary colour is balanced against spherochromatism,
the change of spherical aberration with wavelength, so the paraxial foci of
the three colours can lie far apart while the real images are close. This
module finds each focus three ways, all as axial distances from the lens's
image surface (positive: behind it):

- `paraxial_foci(optic, wavelengths)`: where a ray very close to the axis
  crosses it.
- `best_foci(optic, wavelengths)`: the plane of smallest RMS spot, from the
  rays of a hexapolar pupil, and that RMS.
- `zonal_foci(optic, wavelength, zones)`: where a meridional ray from each
  relative pupil height crosses the axis (a zone's focus); their spread over
  the colours is the spherochromatism.
- `secondary(f_short, f_mid, f_long)`: f_mid − (f_short + f_long)/2.

On axis, the RMS is about the axis; off axis, about the spot's centroid.
===============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

import numpy as np


@dataclass(frozen=True)
class Focus:
    """One wavelength's best focus: its axial distance from the image surface (mm) and the RMS spot there (mm)."""
    wavelength_um: float
    shift: float
    rms: float


def _np(a: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.ravel(np.asarray(be.to_numpy(a), dtype=float))


def _image_rays(optic: Any) -> List[np.ndarray]:
    sg, k = optic.surfaces, len(optic.surfaces)
    return [_np(getattr(sg, a)).reshape(k, -1)[-1] for a in "xyLMN"]


def _axis_crossing(optic: Any, py: np.ndarray, w: float) -> np.ndarray:
    py = np.atleast_1d(np.asarray(py, dtype=float))
    optic.trace_generic(np.zeros_like(py), np.zeros_like(py), np.zeros_like(py), py, w)
    _, y, _, M, N = _image_rays(optic)
    if np.any(M == 0.0):
        raise ValueError("a ray leaves parallel to the axis: no focus")
    return -y * N / M


def paraxial_foci(optic: Any, wavelengths: Sequence[float], *, height: float = 1e-4) -> List[float]:
    """Each wavelength's paraxial focus: where a ray at relative pupil height ``height`` crosses the axis, mm from
    the image surface (positive: behind it)."""
    return [float(_axis_crossing(optic, [height], float(w))[0]) for w in wavelengths]


def zonal_foci(optic: Any, wavelength: float, zones: Sequence[float]) -> List[float]:
    """Where the meridional ray from each relative pupil height in ``zones`` crosses the axis, mm from the image
    surface. Zone 0 is refused (use `paraxial_foci`)."""
    z = np.asarray(zones, dtype=float)
    if np.any(z == 0.0):
        raise ValueError("zone 0 has no crossing: use paraxial_foci")
    return [float(v) for v in _axis_crossing(optic, z, float(wavelength))]


def _rms(x, y, L, M, N, z: float, centred: bool) -> float:
    X, Y = x + z * L / N, y + z * M / N
    if centred:
        X, Y = X - X.mean(), Y - Y.mean()
    return float(np.sqrt(np.mean(X * X + Y * Y)))


def best_foci(optic: Any, wavelengths: Sequence[float], *, field: float = 0.0, span: float = 2.0,
              num_rays: int = 24, tol: float = 1e-6) -> List[Focus]:
    """Each wavelength's plane of smallest RMS spot within ±``span`` mm of the image surface.

    Args:
        field: relative field (Hy), 0 on axis.
        span: the half-width of the search, mm; a minimum at its edge raises ValueError.
        num_rays: rings of Optiland's hexapolar pupil.
        tol: the plane's precision, mm.
    """
    out = []
    for w in wavelengths:
        optic.trace(0.0, float(field), float(w), num_rays=num_rays, distribution="hexapolar")
        x, y, L, M, N = _image_rays(optic)
        ok = np.isfinite(x) & np.isfinite(y)
        rays = [a[ok] for a in (x, y, L, M, N)]
        zs = np.linspace(-span, span, 401)
        r = [_rms(*rays, z, field != 0.0) for z in zs]
        k = int(np.argmin(r))
        if k in (0, len(zs) - 1):
            raise ValueError(f"the best focus at {w} um lies beyond +-{span} mm: widen the span")
        a, b = zs[k - 1], zs[k + 1]
        g = (np.sqrt(5.0) - 1.0) / 2.0
        while b - a > tol:
            c, d = b - g * (b - a), a + g * (b - a)
            if _rms(*rays, c, field != 0.0) < _rms(*rays, d, field != 0.0):
                b = d
            else:
                a = c
        z = 0.5 * (a + b)
        out.append(Focus(float(w), float(z), _rms(*rays, z, field != 0.0)))
    return out


def secondary(f_short: float, f_mid: float, f_long: float) -> float:
    """The secondary spectrum of three foci: the middle wavelength's less the mean of the band's two ends."""
    return float(f_mid) - 0.5 * (float(f_short) + float(f_long))


__all__ = ["Focus", "best_foci", "paraxial_foci", "secondary", "zonal_foci"]
