"""
Python-specific module: lens_operating -- a finished lens read where it is used: MTF through focus and across frequency, the lens stopped down, a finite-conjugate lens's first order, distortion and OPD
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
PYTHON-SPECIFIC MODULE: a lens at its operating point (Shannon, *The Art and Science of Optical Design*, §7.1.3)
===============================================================================
The core's `optical_elements.imaging.operating_point` reads curves; this
samples them from an Optiland ``Optic``, its clear apertures (if it has them)
clipping the bundles:

- `through_focus_mtf(optic, frequency, shifts)`: the polychromatic MTF at one
  frequency at every field, tangential and sagittal, with the image moved by
  each shift from where it stands.
- `best_focus(optic, frequency)`: the image shift where the mean of those
  MTFs is highest (a sweep, then a parabola through the best three).
- `mtf_curves(optic, frequencies)`: the polychromatic MTF at every field and
  azimuth across frequency, beside the aberration-free one at the same
  wavelengths and F-number.
- `stopped_to(optic, f_number)`: a copy with the entrance pupil reduced to give
  that F-number, the apertures and field kept.
- `used_conjugates(optic)`: a finite-conjugate lens's first order as a
  listing prints it "at used conjugates": magnification, track, distances,
  the working F-number at the image (and the rule F(1 + |m|) beside it), the
  pupil magnification and the principal points' separation.
- `distortion_by_field(optic)`: the real chief ray's image height against the
  paraxial one, %, at each field (an object at infinity or at a distance).
- `opd_by_field(optic)`: the wavefront at each field and wavelength, piston
  and tilt removed: its peak-to-valley and largest excursion, and its RMS, in
  waves of each wavelength.

Fields are normalised (0 on axis, 1 at the edge), along y; frequencies in
cycles/mm at the image; shifts in mm along the axis.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.evaluation import diffraction_mtf
from ray_tracing_shapely.optical_elements.imaging.layout import working_f_number
from ray_tracing_shapely.optical_elements.imaging.operating_point import principal_separation

__all__ = ["best_focus", "distortion_by_field", "mtf_curves", "opd_by_field", "stopped_to", "through_focus_mtf",
           "used_conjugates"]


def _np(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.ravel(np.asarray(be.to_numpy(x), dtype=float))


def _gap(optic: Any) -> int:
    return len(optic.surfaces.surfaces) - 2


def _thickness(optic: Any, k: int) -> float:
    s = optic.surfaces.surfaces
    return float(_np(s[k + 1].geometry.cs.z)[0] - _np(s[k].geometry.cs.z)[0])


def _waves(optic: Any, wavelengths: Optional[Sequence[float]]) -> List[float]:
    if wavelengths is not None:
        return [float(w) for w in wavelengths]
    return [float(w.value) for w in optic.wavelengths.wavelengths]


def _fields_hy(optic: Any) -> List[float]:
    ys = [abs(float(f.y)) for f in optic.fields.fields]
    top = max(ys) or 1.0
    return [y / top for y in ys]


def _mtf_sets(optic: Any, ws: Sequence[float], num_rays: int, grid_size: int) -> List[Any]:
    from optiland.mtf import FFTMTF  # noqa: PLC0415
    return [FFTMTF(optic, fields="all", wavelength=w, num_rays=int(num_rays), grid_size=int(grid_size)) for w in ws]


def _at(m: Any, field: int, azimuth: int, q: Sequence[float]) -> np.ndarray:
    f = _np(m.freq_tang[field] if azimuth == 0 else m.freq_sag[field])
    v = _np(m.mtf[field][azimuth])
    n = min(len(f), len(v))
    return np.interp(np.asarray(q, dtype=float), f[:n], v[:n], right=0.0)


def through_focus_mtf(optic: Any, *, frequency: float, shifts: Sequence[float],
                      wavelengths: Optional[Sequence[float]] = None, num_rays: int = 128,
                      grid_size: int = 512) -> Dict[str, Any]:
    """The polychromatic MTF (the wavelengths' mean, each Optiland's ``FFTMTF``) at ``frequency`` at every field,
    with the image moved by each of ``shifts`` from where it stands; the image is put back afterwards.

    Returns:
        ``{"shifts", "fields", "tangential", "sagittal"}``: the last two one list per field, a value per shift.

    Raises:
        ValueError: no shifts, or a frequency not positive.
    """
    if not shifts:
        raise ValueError("no focus shifts")
    if not frequency > 0.0:
        raise ValueError(f"the frequency must be positive, got {frequency}")
    ws = _waves(optic, wavelengths)
    k = _gap(optic)
    nominal = _thickness(optic, k)
    nf = len(optic.fields.fields)
    tang = np.zeros((nf, len(shifts)))
    sag = np.zeros((nf, len(shifts)))
    try:
        for j, dz in enumerate(shifts):
            optic.updater.set_thickness(nominal + float(dz), k)
            for m in _mtf_sets(optic, ws, num_rays, grid_size):
                for i in range(nf):
                    tang[i, j] += _at(m, i, 0, [frequency])[0]
                    sag[i, j] += _at(m, i, 1, [frequency])[0]
    finally:
        optic.updater.set_thickness(nominal, k)
    n = float(len(ws))
    return {"shifts": [float(s) for s in shifts], "fields": _fields_hy(optic),
            "tangential": (tang / n).tolist(), "sagittal": (sag / n).tolist()}


def best_focus(optic: Any, *, frequency: float, span: float = 0.3, points: int = 7,
               field_weights: Optional[Sequence[float]] = None, marches: int = 6, **kw: Any) -> Dict[str, Any]:
    """The image shift (from where the image stands) at which the weighted mean of the tangential and sagittal
    MTFs at ``frequency`` over the fields is highest: a sweep of ``points`` shifts over ±``span``, moved (up to
    ``marches`` times) while its best sample is at an end, then a parabola through the best sample and its
    neighbours. The image is not moved.

    Returns:
        ``{"shift", "mean", "sweep", "inside"}``: the shift, the mean MTF at the best sample, the last sweep
        (`through_focus_mtf`'s record), and whether the best sample ended inside it.

    Raises:
        ValueError: fewer than three points, a span not positive, or weights not one per field.
    """
    if points < 3:
        raise ValueError(f"at least three points, got {points}")
    if not span > 0.0:
        raise ValueError(f"the span must be positive, got {span}")
    nf = len(optic.fields.fields)
    w = np.ones(nf) if field_weights is None else np.asarray(field_weights, dtype=float)
    if w.shape != (nf,):
        raise ValueError(f"one weight per field ({nf}), got {w.shape}")
    centre = 0.0
    for _ in range(int(marches) + 1):
        shifts = centre + np.linspace(-span, span, int(points))
        sweep = through_focus_mtf(optic, frequency=frequency, shifts=shifts.tolist(), **kw)
        both = (np.asarray(sweep["tangential"]) + np.asarray(sweep["sagittal"])) / 2.0
        mean = (w @ both) / w.sum()
        j = int(np.argmax(mean))
        inside = 0 < j < len(shifts) - 1
        if inside:
            break
        centre = float(shifts[j])
    shift = float(shifts[j])
    if inside:
        a, b, c = mean[j - 1], mean[j], mean[j + 1]
        curve = a - 2.0 * b + c
        if curve < 0.0:
            shift += 0.5 * float(shifts[1] - shifts[0]) * (a - c) / curve
    return {"shift": shift, "mean": float(mean[j]), "sweep": sweep, "inside": inside}


def mtf_curves(optic: Any, *, frequencies: Sequence[float], wavelengths: Optional[Sequence[float]] = None,
               num_rays: int = 128, grid_size: int = 512) -> Dict[str, Any]:
    """The polychromatic MTF at every field, tangential and sagittal, at ``frequencies``, with the image where it
    stands; and the aberration-free MTF at the same wavelengths and the lens's working F-number (a frequency past
    Optiland's grid reads 0: raise ``grid_size``).

    Returns:
        ``{"frequencies", "fields", "tangential", "sagittal", "limit"}``: one list per field for the two
        azimuths, a value per frequency; ``limit`` a value per frequency.
    """
    ws = _waves(optic, wavelengths)
    q = [float(v) for v in frequencies]
    nf = len(optic.fields.fields)
    tang = np.zeros((nf, len(q)))
    sag = np.zeros((nf, len(q)))
    for m in _mtf_sets(optic, ws, num_rays, grid_size):
        for i in range(nf):
            tang[i] += _at(m, i, 0, q)
            sag[i] += _at(m, i, 1, q)
    fno = _working_fno(optic)
    limit = [float(np.mean([diffraction_mtf(v, w, fno) for w in ws])) for v in q]
    n = float(len(ws))
    return {"frequencies": q, "fields": _fields_hy(optic), "tangential": (tang / n).tolist(),
            "sagittal": (sag / n).tolist(), "limit": limit}


def _finite(optic: Any) -> bool:
    return not bool(optic.object_surface.is_infinite)


def _working_fno(optic: Any) -> float:
    if not _finite(optic):
        return float(optic.paraxial.FNO())
    u = _np(optic.paraxial.marginal_ray()[1])
    return 1.0 / (2.0 * abs(float(u[-1])))


def stopped_to(optic: Any, f_number: float) -> Any:
    """A copy of the lens with its entrance pupil reduced (or enlarged) to give ``f_number`` at infinity
    (Optiland's ``FNO``): the stop's opening is what changes, the clear apertures, fields and image stay.

    Raises:
        ValueError: an F-number not positive.
    """
    if not f_number > 0.0:
        raise ValueError(f"the F-number must be positive, got {f_number}")
    out = copy.deepcopy(optic)
    epd = float(out.paraxial.EPD())
    now = float(out.paraxial.FNO())
    out.set_aperture(aperture_type="EPD", value=epd * now / float(f_number))
    return out


def used_conjugates(optic: Any) -> Dict[str, float]:
    """A finite-conjugate lens's first order "at used conjugates", from Optiland's paraxial rays.

    Returns:
        ``{"magnification", "object_distance", "image_distance", "overall_length", "track", "efl", "ffl", "bfl",
        "f_number_infinity", "working_f_number", "simple_working_f_number", "pupil_magnification",
        "principal_separation"}``: the object distance to the first surface, the image distance from the last;
        the working F-number 1/(2u′) at the image and the rule F(1 + |m|); the exit pupil's diameter over the
        entrance pupil's.

    Raises:
        ValueError: an object at infinity.
    """
    if not _finite(optic):
        raise ValueError("the object is at infinity: no used conjugates")
    p = optic.paraxial
    k = _gap(optic)
    zs = [float(_np(s.geometry.cs.z)[0]) for s in optic.surfaces.surfaces]
    obj, img = zs[1] - zs[0], _thickness(optic, k)
    oal = zs[k] - zs[1]
    m = float(p.magnification())
    efl = float(p.f2())
    ffl = float(p.F1())
    u = _np(p.marginal_ray()[1])
    bfl_inf = _bfl_infinity(optic)
    mp = float(p.XPD()) / float(p.EPD())
    f_inf = efl / float(p.EPD())
    return {"magnification": m, "object_distance": obj, "image_distance": img, "overall_length": oal,
            "track": obj + oal + img, "efl": efl, "ffl": ffl, "bfl": bfl_inf, "f_number_infinity": f_inf,
            "working_f_number": 1.0 / (2.0 * abs(float(u[-1]))),
            "simple_working_f_number": working_f_number(f_inf, m),
            "pupil_magnification": mp, "principal_separation": principal_separation(efl, ffl, bfl_inf, oal)}


def _bfl_infinity(optic: Any) -> float:
    """The back focus for an object at infinity: a paraxial ray parallel to the axis traced from the first
    surface (Optiland's marginal ray starts from the finite object)."""
    s = optic.surfaces.surfaces
    k = _gap(optic)
    w = float(optic.primary_wavelength)
    y, u = 1.0, 0.0
    n = float(_np(s[0].material_post.n(w))[0])
    for i in range(1, k + 1):
        c = float(_np(s[i].geometry.radius)[0])
        curv = 0.0 if not math.isfinite(c) else 1.0 / c
        n2 = float(_np(s[i].material_post.n(w))[0])
        u = (n * u - y * (n2 - n) * curv) / n2
        n = n2
        if i < k:
            y += u * _thickness(optic, i)
    return -y / u


def distortion_by_field(optic: Any, fields: Optional[Sequence[float]] = None) -> List[Dict[str, float]]:
    """At each normalised field (the lens's own when omitted): the real chief ray's image height at the primary
    wavelength against the paraxial one (the paraxial chief ray's at the full field, scaled by the object height,
    or by tan θ for field angles), and the distortion in %.

    Raises:
        ValueError: fields whose paraxial chief ray lands on the axis (the largest field not positive).
    """
    import optiland.backend as be  # noqa: PLC0415
    hy = _fields_hy(optic) if fields is None else [float(h) for h in fields]
    w = float(optic.primary_wavelength)
    yc = _np(optic.paraxial.chief_ray()[0])[-1]
    if yc == 0.0:
        raise ValueError("the paraxial chief ray reaches the axis: give the fields as positive heights or angles")
    finite = _finite(optic)
    top = math.radians(max(abs(float(f.y)) for f in optic.fields.fields))
    out = []
    for H in hy:
        if H == 0.0:
            out.append({"Hy": 0.0, "real": 0.0, "paraxial": 0.0, "percent": 0.0})
            continue
        rays = optic.trace_generic(be.array([0.0]), be.array([H]), be.array([0.0]), be.array([0.0]), w)
        real = float(_np(rays.y)[0])
        par = float(yc) * (H if finite else math.tan(H * top) / math.tan(top))
        out.append({"Hy": H, "real": real, "paraxial": par, "percent": 100.0 * (real / par - 1.0)})
    return out


def opd_by_field(optic: Any, fields: Optional[Sequence[float]] = None,
                 wavelengths: Optional[Sequence[float]] = None, *, num_rays: int = 48) -> List[Dict[str, Any]]:
    """The wavefront at each field and wavelength (Optiland's ``Wavefront`` on a uniform pupil, its vignetting
    applied), the piston and tilt removed, the focus where the image stands.

    Returns:
        One record per field: ``{"Hy", "pv", "max_abs", "rms"}``, each the worst over the wavelengths, in waves
        of that wavelength; and ``by_wavelength`` with each wavelength's three.
    """
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    hy = _fields_hy(optic) if fields is None else [float(h) for h in fields]
    ws = _waves(optic, wavelengths)
    out = []
    for H in hy:
        each = []
        for w in ws:
            wf = Wavefront(optic, fields=[(0.0, H)], wavelengths=[w], num_rays=int(num_rays), distribution="uniform")
            d = wf.get_data(wf.fields[0], wf.wavelengths[0])
            a = _np(d.opd)
            x, y = _np(d.pupil_x), _np(d.pupil_y)
            ok = np.isfinite(a)
            a, x, y = a[ok], x[ok], y[ok]
            m = np.c_[np.ones_like(a), x, y]
            a = a - m @ np.linalg.lstsq(m, a, rcond=None)[0]
            each.append({"wavelength_um": w, "pv": float(a.max() - a.min()), "max_abs": float(np.abs(a).max()),
                         "rms": float(np.sqrt(np.mean(a * a)))})
        out.append({"Hy": H, "pv": max(e["pv"] for e in each), "max_abs": max(e["max_abs"] for e in each),
                    "rms": max(e["rms"] for e in each), "by_wavelength": each})
    return out
