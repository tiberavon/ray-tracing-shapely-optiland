"""
Python-specific module: lens_measures -- a lens's wavefront from its ray fans, its geometric MTF by summation and Conrady's chromatic wavefront, each beside Optiland's own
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
Aberrations measured on an Optiland lens, each by a second route
===============================================================================
The core's `ray_measures` turns traced rays into measures. Here the rays are
Optiland's real rays, and each measure stands beside Optiland's own:

- `ray_fan(optic, field_hy, axis=)`: transverse aberrations along the
  tangential (``"y"``) or sagittal (``"x"``) section of the pupil (NaN where the
  optic's apertures stop a ray), from the chief
  ray's image point, and the image space's n′sinU′ of that field's beam (its
  rim rays' sines measured from the chief ray: off axis the beam narrows, and
  the axial value integrates a tangential fan 10-20 % too wide).
- `opd_at(optic, field_hy, px, py)`: Optiland's wavefront (its chief-ray
  reference sphere) at given relative pupil points, in lengths.
- `fan_wavefront(optic, field_hy, axis=)`: the wavefront along a fan by
  integrating its transverse aberrations (`ray_measures.wavefront_from_fan`)
  beside `opd_at` at the same points.
- `ring_mtf(optic, field_hy, frequencies)`: the geometric MTF by summation over
  equal-area rings (`ray_measures.geometric_mtf`), tangential and sagittal, with
  the aberration-free factor at the cutoff 1/(λN) of Optiland's paraxial
  F-number N.
- `conrady_fan(optic, field_hy, px, py, short_um=, long_um=)`: Conrady's D − D,
  δW = Σ (n_short − n_long)(D_chief − D), from one trace at the primary
  wavelength; `chromatic_opd_difference` is Optiland's wavefront at the two
  wavelengths, subtracted.

**Reference.** Optiland's wavefront at each wavelength is measured from that
wavelength's chief ray. On axis this is the same image point for every
wavelength. Off axis it takes out the lateral colour as a tilt, which
Conrady's sum keeps: remove the tilt from both before comparing.

**Where they hold.** Both second routes assume a wavefront of a few waves.
The fan integral maps the relative pupil linearly onto the image space's
sines; with pupil distortion or a large defocus it drifts by a few per cent
of the peak-to-valley. Conrady's sum is first order in δn: between two close
wavelengths it agrees with the subtraction to a fraction of a per cent, while
across F to C on a colour-corrected lens (where the difference is a small
residual) the second-order part stays, a few hundredths of a wave on axis.
===============================================================================
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.ray_measures import (conrady_delta_w, equal_area_rings,
                                                                       geometric_mtf, wavefront_from_fan)


def _np(x: Any) -> np.ndarray:
    return np.asarray(getattr(x, "numpy", lambda: x)() if hasattr(x, "numpy") else x, dtype=float).ravel()


def _w(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength if wavelength_um is None else wavelength_um)


def _image_index(optic: Any, w: float) -> float:
    return float(_np(optic.surfaces[-2].material_post.n(w))[0])


def _trace(optic: Any, hy: float, px, py, w: float):
    px, py = np.atleast_1d(np.asarray(px, dtype=float)), np.atleast_1d(np.asarray(py, dtype=float))
    rays = optic.trace_generic(Hx=0.0, Hy=float(hy), Px=px, Py=py, wavelength=w)
    return rays


def ray_fan(optic: Any, field_hy: float, *, axis: str = "y", rho: Optional[Sequence[float]] = None,
            wavelength_um: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Transverse aberrations along one section of the pupil, from the chief ray's point on the image surface.

    Args:
        optic: an Optiland ``Optic``.
        field_hy: the relative field, 0 … 1.
        axis: ``"y"`` for the tangential section (y errors), ``"x"`` for the sagittal (x errors).
        rho: relative pupil coordinates; 41 from −1 to 1 when None.
        wavelength_um: the primary wavelength when None.

    Returns:
        ``rho``, ``transverse`` (lengths; NaN where a surface's aperture stops the ray), ``passes`` (the rays the
        optic's apertures let through), and ``n_sin_u``, the image space's n′sinU′ of this field's beam in this
        section: the mean of the rim rays' sines measured from the chief ray (signed: negative for a beam converging
        from above; on axis, the marginal ray's n′M′).

    Raises:
        ValueError: an axis other than x or y, a ray that does not reach the image, or a chief ray the apertures stop.
    """
    if axis not in ("x", "y"):
        raise ValueError(f"the fan's axis is 'x' or 'y', got {axis!r}")
    w = _w(optic, wavelength_um)
    r = np.linspace(-1.0, 1.0, 41) if rho is None else np.asarray(rho, dtype=float)
    px, py = (r, np.zeros_like(r)) if axis == "x" else (np.zeros_like(r), r)
    chief = _trace(optic, field_hy, 0.0, 0.0, w)
    cx, cy = _np(chief.x)[0], _np(chief.y)[0]
    rays = _trace(optic, field_hy, px, py, w)
    t = _np(rays.x) - cx if axis == "x" else _np(rays.y) - cy
    if not np.all(np.isfinite(t)):
        raise ValueError("a ray of the fan did not pass")
    if not _np(chief.i)[0] > 0.0:
        raise ValueError("the optic's apertures stop the chief ray")
    passes = _np(rays.i) > 0.0
    t = np.where(passes, t, np.nan)
    rim = _trace(optic, field_hy, [1.0, -1.0] if axis == "x" else [0.0, 0.0],
                 [0.0, 0.0] if axis == "x" else [1.0, -1.0], w)
    cd = np.array([_np(chief.L)[0], _np(chief.M)[0], _np(chief.N)[0]])
    e = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 1.0, 0.0])
    side = np.cross(np.cross(cd, e), cd)  # the section's direction normal to the chief ray
    side = side / np.linalg.norm(side)
    s_up, s_lo = (float(np.dot(np.array([_np(rim.L)[k], _np(rim.M)[k], _np(rim.N)[k]]), side)) for k in (0, 1))
    if not (np.isfinite(s_up) and np.isfinite(s_lo)):
        raise ValueError("a rim ray of the fan did not pass")
    n_sin_u = _image_index(optic, w) * (s_up - s_lo) / 2.0
    return {"rho": r, "transverse": t, "passes": passes, "n_sin_u": float(n_sin_u)}


class _Points:
    """A pupil distribution of given relative points, for Optiland's ``Wavefront``."""

    def __init__(self, px, py):
        import optiland.backend as be  # noqa: PLC0415
        self.x = be.array(np.asarray(px, dtype=float))
        self.y = be.array(np.asarray(py, dtype=float))


def opd_at(optic: Any, field_hy: float, px: Sequence[float], py: Sequence[float], *,
           wavelength_um: Optional[float] = None) -> np.ndarray:
    """Optiland's wavefront (chief-ray reference sphere, the chief ray's path minus the ray's) at the relative pupil
    points (px, py), in lengths."""
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    w = _w(optic, wavelength_um)
    wf = Wavefront(optic, fields=[(0.0, float(field_hy))], wavelengths=[w], distribution=_Points(px, py))
    d = wf.get_data(wf.fields[0], wf.wavelengths[0])
    return _np(d.opd) * w * 1e-3


def fan_wavefront(optic: Any, field_hy: float, *, axis: str = "y", num: int = 41,
                  wavelength_um: Optional[float] = None) -> Dict[str, np.ndarray]:
    """The wavefront along a fan by two routes: the transverse aberrations integrated, and Optiland's at the same
    pupil points.

    Returns:
        ``rho``, ``transverse``, ``n_sin_u``, ``integrated`` and ``optiland`` (lengths).
    """
    fan = ray_fan(optic, field_hy, axis=axis, rho=np.linspace(-1.0, 1.0, int(num)), wavelength_um=wavelength_um)
    r = fan["rho"]
    px, py = (r, np.zeros_like(r)) if axis == "x" else (np.zeros_like(r), r)
    if not np.all(fan["passes"]):
        raise ValueError("the optic's apertures stop part of the fan: the integral needs the whole pupil")
    fan["integrated"] = wavefront_from_fan(r, fan["transverse"], fan["n_sin_u"])
    fan["optiland"] = opd_at(optic, field_hy, px, py, wavelength_um=wavelength_um)
    return fan


def ring_mtf(optic: Any, field_hy: float, frequencies: Sequence[float], *, rings: int = 12,
             wavelength_um: Optional[float] = None, diffraction: bool = True) -> Dict[str, np.ndarray]:
    """The geometric MTF by summation over `ray_measures.equal_area_rings` (2·rings² rays), tangential (y errors)
    and sagittal (x errors), times the aberration-free MTF at the cutoff 1/(λN) when ``diffraction``. Rays the
    optic's apertures stop are left out (their intensity is the weight), and ``passing`` is the share kept.

    Raises:
        ValueError: a ray of the pattern that does not reach the image, or none that the apertures let through.
    """
    w = _w(optic, wavelength_um)
    px, py = equal_area_rings(rings)
    rays = _trace(optic, field_hy, px, py, w)
    x, y = _np(rays.x), _np(rays.y)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("a ray of the ring pattern did not pass")
    wt = _np(rays.i)
    keep = wt > 0.0
    if not np.any(keep):
        raise ValueError("the optic's apertures stop every ray of the ring pattern")
    cutoff = 1.0 / (w * 1e-3 * float(optic.paraxial.FNO())) if diffraction else None
    f = np.asarray(frequencies, dtype=float)
    return {"frequencies": f, "tangential": geometric_mtf(y[keep], f, weights=wt[keep], cutoff=cutoff),
            "sagittal": geometric_mtf(x[keep], f, weights=wt[keep], cutoff=cutoff), "cutoff": cutoff,
            "passing": float(np.mean(keep))}


def _space_lengths(optic: Any) -> np.ndarray:
    # Optiland records the ray points in global coordinates.
    sg = optic.surfaces
    x = np.array([_np(sg.x[i]) for i in range(1, len(optic.surfaces))])
    y = np.array([_np(sg.y[i]) for i in range(1, len(optic.surfaces))])
    z = np.array([_np(sg.z[i]) for i in range(1, len(optic.surfaces))])
    return np.sqrt(np.diff(x, axis=0) ** 2 + np.diff(y, axis=0) ** 2 + np.diff(z, axis=0) ** 2).T


def conrady_fan(optic: Any, field_hy: float, px: Sequence[float], py: Sequence[float], *, short_um: float,
                long_um: float, wavelength_um: Optional[float] = None) -> np.ndarray:
    """Conrady's δW = Σ (n_short − n_long)(D_chief − D) at the relative pupil points, from the rays traced at the
    primary wavelength (``wavelength_um``), over the spaces from the first surface to the image.

    Raises:
        ValueError: a dispersive object or image space (the sum needs both outside the glass), or a ray that does
            not pass.
    """
    w = _w(optic, wavelength_um)
    k = len(optic.surfaces)
    dn = np.array([float(_np(optic.surfaces[i].material_post.n(short_um))[0])
                   - float(_np(optic.surfaces[i].material_post.n(long_um))[0]) for i in range(k - 1)])
    if dn[0] != 0.0 or dn[-1] != 0.0:
        raise ValueError("the object and image spaces must not disperse")
    _trace(optic, field_hy, 0.0, 0.0, w)
    chief = _space_lengths(optic)[0]
    _trace(optic, field_hy, px, py, w)
    rays = _space_lengths(optic)
    if not np.all(np.isfinite(rays)):
        raise ValueError("a ray did not pass")
    return conrady_delta_w(dn[1:], chief, rays)


def chromatic_opd_difference(optic: Any, field_hy: float, px: Sequence[float], py: Sequence[float], *,
                             short_um: float, long_um: float) -> np.ndarray:
    """Optiland's wavefront at ``short_um`` less that at ``long_um``, at the same relative pupil points, in lengths."""
    return (opd_at(optic, field_hy, px, py, wavelength_um=short_um)
            - opd_at(optic, field_hy, px, py, wavelength_um=long_um))


__all__ = ["chromatic_opd_difference", "conrady_fan", "fan_wavefront", "opd_at", "ray_fan", "ring_mtf"]
