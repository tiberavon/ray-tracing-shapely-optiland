"""
Python-specific module: lens_evaluation -- a sequential lens's image measured: Strehl ratio, wavefront, MTF, encircled energy, the sine condition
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
PYTHON-SPECIFIC MODULE: lens evaluation (Sasián, *Introduction to Lens Design*, chapter 9)
===============================================================================
The core's `optical_elements.imaging.evaluation` holds the closed forms; this
measures an Optiland ``Optic`` against them, by Optiland's diffraction and real
rays:

- `strehl_fft(optic, field)`: the peak of Optiland's FFT point spread function,
  as a share of the aberration-free peak.
- `strehl_seidel(optic, field)`: the same from the lens's wave coefficients
  alone (eq. 9.3 with the tilt removed, then Shack's eq. 9.2): the second route,
  which holds at the paraxial image plane and while the higher orders are small.
- `rms_wavefront(optic, field)`: the wavefront's RMS from Optiland's real rays,
  tilt and piston removed, in waves.
- `mtf_at(optic, field, frequencies)`: Optiland's FFT MTF, tangential and
  sagittal, at the frequencies asked.
- `ee_radius_um(optic, field, fraction)`: the radius holding a share of the
  geometric spot's light (all wavelengths, about its centroid; the book's
  "geometrical" encircled energy, §9.1.3).
- `sine_condition(optic)`: the offence against the sine condition across the
  pupil, for an object at infinity (eq. A5.5).
- `diffraction_limit(optic)`: the Airy radius and the MTF cut-off at the lens's
  working F-number.
- `evaluate(optic, spec)`: every `QualityTarget` of a specification, read and
  judged.

The diffraction readings are monochromatic, at the primary wavelength; the
spot readings use all the lens's wavelengths. The field is normalised (0 on
axis, 1 at the edge), along y.
===============================================================================
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ray_tracing_shapely.optical_elements.imaging import (airy_radius_um, cutoff_frequency, sine_condition_offence,
                                                          strehl_from_rms, wavefront_rms)
from ray_tracing_shapely_optiland.imaging import wave_coefficients
from ray_tracing_shapely_optiland.lens_design import QUALITY_KINDS, QualityTarget, Specification


def _np(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.ravel(np.asarray(be.to_numpy(x), dtype=float))


def _primary(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)


def strehl_fft(optic: Any, field: float = 0.0, wavelength_um: Optional[float] = None, *, num_rays: int = 128,
               grid_size: int = 1024) -> float:
    """The Strehl ratio from Optiland's FFT point spread function at the image surface as it stands.

    ``num_rays`` across the pupil and ``grid_size`` set the sampling; the defaults hold the ratio to about 0.01
    on a lens with a few tenths of a wave.
    """
    from optiland.psf import FFTPSF  # noqa: PLC0415
    psf = FFTPSF(optic, (0.0, float(field)), _primary(optic, wavelength_um), num_rays=num_rays, grid_size=grid_size)
    return float(psf.strehl_ratio())


def strehl_seidel(optic: Any, field: float = 0.0) -> float:
    """The Strehl ratio from the lens's wave coefficients at the primary wavelength (eqs. 9.3 and 9.2).

    The tilt is removed (a tilt moves the peak, it does not lower it); the focus is the paraxial one. It agrees
    with `strehl_fft` when the image surface is at the paraxial focus and the higher orders are small.
    """
    W = {k: v for k, v in wave_coefficients(optic).items() if k != "W220P"}
    return strehl_from_rms(wavefront_rms(W, float(field), remove_tilt=True))


def rms_wavefront(optic: Any, field: float = 0.0, wavelength_um: Optional[float] = None, *,
                  num_rays: int = 64) -> float:
    """The RMS of the real wavefront in the exit pupil, in waves, tilt and piston removed (the reference of a
    Strehl ratio), from Optiland's `Wavefront` on a uniform pupil."""
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    w = _primary(optic, wavelength_um)
    wf = Wavefront(optic, fields=[(0.0, float(field))], wavelengths=[w], num_rays=num_rays, distribution="uniform")
    data = wf.get_data(wf.fields[0], wf.wavelengths[0])
    opd = _np(wf.fit_and_remove_tilt(data, remove_piston=True))
    opd = opd[np.isfinite(opd)]
    return float(np.sqrt(np.mean(opd ** 2)))


def mtf_at(optic: Any, field: float, frequencies: Sequence[float], wavelength_um: Optional[float] = None, *,
           num_rays: int = 128, grid_size: int = 512) -> Dict[str, List[float]]:
    """Optiland's FFT MTF at ``frequencies`` (lp/mm): ``{"T": [...], "S": [...]}``, tangential and sagittal.

    Raises:
        ValueError: a frequency beyond the range Optiland's grid reaches (raise ``grid_size``), or below 0.
    """
    from optiland.mtf import FFTMTF  # noqa: PLC0415
    m = FFTMTF(optic, fields=[(0.0, float(field))], wavelength=_primary(optic, wavelength_um), num_rays=num_rays,
               grid_size=grid_size)
    out: Dict[str, List[float]] = {}
    for key, k, axis in (("T", 0, m.freq_tang[0]), ("S", 1, m.freq_sag[0])):
        f, v = _np(axis), _np(m.mtf[0][k])
        n = min(len(f), len(v))
        f, v = f[:n], v[:n]
        for q in frequencies:
            if q < 0.0 or q > f[-1]:
                raise ValueError(f"{q:g} lp/mm is outside the MTF's range 0..{f[-1]:.1f} lp/mm")
        out[key] = [float(np.interp(q, f, v)) for q in frequencies]
    return out


def ee_radius_um(optic: Any, field: float = 0.0, fraction: float = 0.8, *, rings: int = 32) -> float:
    """The radius holding ``fraction`` of the geometric spot's light, µm, about its centroid: all the lens's
    wavelengths, the pupil sampled uniformly. NaN when a ray is lost.

    Raises:
        ValueError: a fraction outside (0, 1].
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"a fraction of the light is in (0, 1], got {fraction}")
    xs, ys = [], []
    for w in optic.wavelengths.wavelengths:
        rays = optic.trace(0.0, float(field), float(w.value), rings, "uniform")
        xs.append(_np(rays.x))
        ys.append(_np(rays.y))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not (np.isfinite(x) & np.isfinite(y)).all():
        return math.nan
    r = np.sort(np.hypot(x - x.mean(), y - y.mean()))
    return 1000.0 * float(np.quantile(r, fraction))


def sine_condition(optic: Any, pupils: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
                   wavelength_um: Optional[float] = None) -> List[Dict[str, float]]:
    """The offence against the sine condition at each pupil height, for an object at infinity (eq. A5.5): the real
    marginal ray's sin U′ against the paraxial slope of the ray of the same height.

    Raises:
        ValueError: an object at a finite distance (not yet), or a ray that does not reach the image.
    """
    if not optic.object_surface.is_infinite:
        raise ValueError("sine_condition: the object must be at infinity")
    w = _primary(optic, wavelength_um)
    _, u = optic.paraxial.marginal_ray()
    u_image = float(_np(u)[-1])
    out = []
    for p in pupils:
        optic.trace_generic(0.0, 0.0, 0.0, float(p), w)
        M = float(_np(optic.surfaces.M)[-1])
        if not math.isfinite(M):
            raise ValueError(f"sine_condition: the ray at pupil {p:g} does not reach the image")
        out.append({"pupil": float(p), "offence": sine_condition_offence(M, u_image * float(p))})
    return out


def diffraction_limit(optic: Any, wavelength_um: Optional[float] = None) -> Dict[str, float]:
    """The aberration-free lens at the same working F-number: the first dark ring's radius (µm) and the MTF's
    cut-off (lp/mm)."""
    fno = float(_np(optic.paraxial.FNO())[0])
    w = _primary(optic, wavelength_um)
    return {"f_number": fno, "wavelength_um": w, "airy_radius_um": airy_radius_um(w, fno),
            "cutoff_lp_mm": cutoff_frequency(w, fno)}


def read_target(optic: Any, target: QualityTarget) -> Dict[str, Any]:
    """One target read on the lens: ``{"target", "kind", "field", "limit", "value", "ok"}``. For an MTF in both
    directions the value is the lower of the two."""
    if target.kind == "mtf":
        m = mtf_at(optic, target.field, [float(target.frequency)])
        values = {"T": m["T"][0], "S": m["S"][0]}
        value = min(values.values()) if target.direction == "both" else values[target.direction]
    elif target.kind == "strehl":
        value = strehl_fft(optic, target.field)
    elif target.kind == "rms_wavefront":
        value = rms_wavefront(optic, target.field)
    else:
        value = ee_radius_um(optic, target.field, 0.8)
    at_least = QUALITY_KINDS[target.kind] == "at least"
    ok = math.isfinite(value) and (value >= target.limit if at_least else value <= target.limit)
    return {"target": target.words(), "kind": target.kind, "field": target.field, "limit": target.limit,
            "value": float(value), "ok": bool(ok)}


def evaluate(optic: Any, spec: Specification) -> List[Dict[str, Any]]:
    """Every quality target of ``spec`` read on ``optic`` (`read_target`), in the specification's order."""
    return [read_target(optic, t) for t in spec.quality]


__all__ = ["diffraction_limit", "ee_radius_um", "evaluate", "mtf_at", "read_target", "rms_wavefront",
           "sine_condition", "strehl_fft", "strehl_seidel"]
