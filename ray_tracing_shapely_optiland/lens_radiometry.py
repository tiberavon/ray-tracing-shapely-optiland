"""
Python-specific module: lens_radiometry -- a lens's relative illumination by three routes: the 3D trace's power onto the image, Optiland's direction-cosine area, and cos^4 times the pupil area its apertures pass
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
PYTHON-SPECIFIC MODULE: a lens's image irradiance across the field (Shannon, *The Art and Science of Optical Design*, §2.1.4)
===============================================================================
The core's `optical_elements.imaging.radiometry` holds the closed forms;
this measures an Optiland ``Optic`` (an object at infinity, fields as
angles) with clear apertures ``radii``, one per surface:

- `chief_ray_heights(optic, angles_deg)`: the real chief ray's image height.
- `pupil_area_share(optic, radii, angles_deg)`: the share of the entrance
  pupil's area its apertures pass at each field, from a grid of real rays
  over a pupil `lens_vignetting.WIDE` times the lens's (the book's
  vignetting factor V_θ).
- `covering_beam(optic, radii, angle_deg)`: a beam that covers every ray
  the apertures pass, aimed at the pupil real rays find (behind glass the
  line through the stop's centre is not the chief ray, and off axis a
  stopped-down lens's pupil grows past its axial size).
- `power_3d(optic, radii, angle_deg)`: the lens's section with its apertures
  (`LensSection.per_face`), revolved, lit by one parallel beam wider than the
  pupil, traced in 3D: the power of the rays that pass every refracting face
  once, in order, to the image (the 3D trace reflects at each face with
  Fresnel's share, so a ghost or a ray turned back is not counted, and a ray
  that misses the lens, which has no barrel, is not counted either), with its
  binomial noise; the area of the beam that power stands for.
- `relative_illumination_routes(optic, radii, angles_deg)`: the three routes
  side by side: the 3D power over the image area per solid angle
  (`radiometry.illumination_from_power`), Optiland's `RelativeIllumination`
  (the exit pupil's projected solid angle in direction cosines, its rays cut
  by the apertures), and cos⁴θ·V_θ; and the 3D trace's transmission on the
  axis.
- `accepted_etendue(optic, gate)`: the share of a gate's étendue the lens
  accepts (`C-LIGHT-05`). The lens is held backwards: its image is the gate
  of a nonimaging optic (a Köhler integrator's, a cup's mouth), its object
  the target at infinity. At each gate height a grid of real rays over the
  pupil draws the lens's cone in direction cosines (L, M), each cell weighted
  by the Jacobian of the pupil-to-(L, M) map; the share is the area of that
  cone inside the gate's disc of radius n sin θ (centred on the gate's tilt
  × height, reversed into the lens's frame), over π (n sin θ)². The gate's
  share is the average over its area. A telecentric reading, the gate's own,
  and the best a field lens could give (the best tilt of the gate's cones)
  are returned together.

The stop's entry in ``radii`` is its opening, and it is what passes: to stop
the lens down, scale that entry with the F-number (and the entrance pupil,
`lens_operating.stopped_to`), as a lens's iris does. The 3D trace runs at the
primary wavelength; so do the other routes.

Optiland's route measures the exit pupil's solid angle in image space. On a
singlet with its stop in front it reads a rising illumination (1.017 at 10°)
where the 3D power, energy conservation (the stop's area times cos θ over the
image area per solid angle) and Sasián's eq. 13.6 all give 0.96. On a double
Gauss at full aperture the routes agree; stopped down, Optiland reads the
edge of the field low against the 3D power and the pupil's area, and lower
as its pupil sampling is refined. Read it beside the others.
===============================================================================
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.radiometry import area_jacobian, cos4, illumination_from_power
from ray_tracing_shapely_optiland.lens_vignetting import WIDE, _widened, with_apertures

__all__ = ["AcceptedEtendue", "accepted_etendue", "chief_ray_heights", "covering_beam", "power_3d", "pupil_area_share",
           "relative_illumination_routes"]


def _np(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.ravel(np.asarray(be.to_numpy(x), dtype=float))


def _top_deg(optic: Any) -> float:
    if not bool(optic.object_surface.is_infinite):
        raise ValueError("the object must be at infinity, its fields angles")
    top = max(abs(float(f.y)) for f in optic.fields.fields)
    if not top > 0.0:
        raise ValueError("the lens needs a field angle above 0")
    return top


def _check_radii(optic: Any, radii: Sequence[float]) -> None:
    n = len(optic.surfaces.surfaces) - 2
    if len(radii) != n:
        raise ValueError(f"one clear radius per surface ({n}), got {len(radii)}")


def chief_ray_heights(optic: Any, angles_deg: Sequence[float], wavelength_um: Optional[float] = None) -> List[float]:
    """The real chief ray's height on the image surface at each field angle (degrees, within the lens's largest
    field), at the primary wavelength by default.

    Raises:
        ValueError: an object at a finite distance, or an angle beyond the lens's largest field.
    """
    top = _top_deg(optic)
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    a = np.asarray(angles_deg, dtype=float)
    if np.any(np.abs(a) > top * (1 + 1e-12)):
        raise ValueError(f"an angle beyond the largest field {top} deg")
    hy = a / top
    rays = optic.trace_generic(np.zeros(hy.size), hy, np.zeros(hy.size), np.zeros(hy.size), w)
    return [float(v) for v in _np(rays.y)]


def pupil_area_share(optic: Any, radii: Sequence[float], angles_deg: Sequence[float], *, grid: int = 401,
                     wavelength_um: Optional[float] = None) -> List[float]:
    """The share of the entrance pupil's area (π(EPD/2)²) that the apertures ``radii`` pass at each field angle:
    real rays on a ``grid`` × ``grid`` square over a pupil `WIDE` times the lens's, each passing or stopped.

    Raises:
        ValueError: not one radius per surface, an object at a finite distance, or a grid under 51.
    """
    _check_radii(optic, radii)
    top = _top_deg(optic)
    if grid < 51:
        raise ValueError(f"the grid needs at least 51 points across, got {grid}")
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    wide = _widened(with_apertures(optic, radii))
    g = np.linspace(-1.0, 1.0, int(grid))
    X, Y = np.meshgrid(g, g)
    X, Y = X.ravel(), Y.ravel()
    cell = (g[1] - g[0]) ** 2 * WIDE * WIDE                # in units of the lens's own pupil radius squared
    out = []
    for a in angles_deg:
        rays = wide.trace_generic(np.zeros(X.size), np.full(X.size, float(a) / top), X, Y, w)
        passed = int(np.count_nonzero(_np(rays.i) > 0.0))
        out.append(passed * cell / math.pi)
    return out


def covering_beam(optic: Any, radii: Sequence[float], angle_deg: float, *, grid: int = 121,
                  margin: float = 0.05) -> Dict[str, float]:
    """A parallel beam at ``angle_deg`` that covers every ray the apertures ``radii`` pass, from a widened grid of
    real rays: the heights ``low`` and ``high`` where its edges cross the first vertex's plane (in the plane of
    the field), its ``depth`` across that plane, each ``margin`` × the entrance pupil wider on every side, and
    the ``area`` of its elliptical cross-section. Behind glass the line through the stop's centre is not the
    real chief ray, and off axis the pupil a stopped-down lens passes grows past its axial size, so a round beam
    sized and centred from the stop alone would clip it.

    Raises:
        ValueError: not one radius per surface, an object at a finite distance, a grid under 51, or no ray
            passed.
    """
    _check_radii(optic, radii)
    top = _top_deg(optic)
    if grid < 51:
        raise ValueError(f"the grid needs at least 51 points across, got {grid}")
    epd = float(optic.paraxial.EPD())
    wide = _widened(with_apertures(optic, radii))
    g = np.linspace(-1.0, 1.0, int(grid))
    X, Y = np.meshgrid(g, g)
    X, Y = X.ravel(), Y.ravel()
    rays = wide.trace_generic(np.zeros(X.size), np.full(X.size, float(angle_deg) / top), X, Y,
                              float(optic.primary_wavelength))
    ok = _np(rays.i) > 0.0
    if not np.any(ok):
        raise ValueError(f"no ray passes the apertures at {angle_deg} deg")
    unit = WIDE * epd / 2.0                                # mm in the entrance pupil per pupil coordinate
    pad = (2.0 / (grid - 1)) * unit + margin * epd        # a grid cell past the last ray that passed, and margin
    t = math.tan(math.radians(float(angle_deg)))
    shift = float(optic.paraxial.EPL()) * t                # the pupil's plane to the first vertex's, along the rays
    low = float(np.min(Y[ok])) * unit - pad - shift
    high = float(np.max(Y[ok])) * unit + pad - shift
    depth = 2.0 * (float(np.max(np.abs(X[ok]))) * unit + pad)
    width = (high - low) * math.cos(math.radians(float(angle_deg)))
    return {"low": low, "high": high, "depth": depth, "area": math.pi * width * depth / 4.0}


def _sequence(records: Sequence[Any]) -> tuple:
    clean = Counter(r.faces for r in records if r.faces and len(set(r.faces)) == len(r.faces)
                    and not any("RIM" in f or "stop" in f for f in r.faces))
    if not clean:
        raise ValueError("no ray crossed the lens in 3D")
    longest = max(len(k) for k in clean)
    return max((k for k in clean if len(k) == longest), key=lambda k: clean[k])


def power_3d(optic: Any, radii: Sequence[float], angle_deg: float, *, beam_diameter: Optional[float] = None,
             rays: int = 50_000, seed: int = 1) -> Dict[str, Any]:
    """The power that reaches the image through every refracting face once, in order, from one parallel beam of
    1 W at ``angle_deg``, uniform over its cross-section: by default `covering_beam`'s ellipse, aimed at the
    pupil real rays find; with ``beam_diameter``, a disc of that diameter centred on the line through the stop's
    centre. The lens's section carries ``radii`` as each face's rim and the stop's opening
    (`LensSection.per_face`), revolved and traced in 3D. A beam much wider than the lens's rims can pass around the outside of
    a stop in air (the section's stop is a ring of finite width), so keep a given diameter near the pupil's.

    Returns:
        ``{"angle_deg", "power", "sigma", "rays", "beam_area", "area", "faces"}``: the power (W of the beam's 1),
        its binomial standard deviation, the rays traced, the beam's area, the area of the beam the power stands
        for (power × beam area), and the face sequence counted.

    Raises:
        ValueError: not one radius per surface, an object at a finite distance, or no ray through the lens.
    """
    from ray_tracing_shapely_optiland.blocks import to_3d, trace_3d  # noqa: PLC0415
    from ray_tracing_shapely_optiland.lens_section import section_of  # noqa: PLC0415
    _check_radii(optic, radii)
    _top_deg(optic)
    sec = replace(section_of(optic), semi_diameters=tuple(float(r) for r in radii), per_face=True)
    if beam_diameter is None:
        cover = covering_beam(optic, radii, angle_deg)
        scene = sec.lit_scene([float(angle_deg)], 0.0, pupils=[(cover["low"], cover["high"])],
                              depths=[cover["depth"]])
        area = cover["area"]
    else:
        d = float(beam_diameter)
        scene = sec.lit_scene([float(angle_deg)], d)
        area = math.pi * d * d / 4.0
    res = trace_3d(to_3d(scene, "revolve"), rays=int(rays), seed=int(seed))
    records = res.trace.records
    seq = _sequence(records)
    n = len(records)
    k = sum(1 for r in records if r.faces == seq)
    p = k / n
    return {"angle_deg": float(angle_deg), "power": p, "sigma": math.sqrt(p * (1.0 - p) / n), "rays": n,
            "beam_area": area, "area": p * area, "faces": list(seq)}


def relative_illumination_routes(optic: Any, radii: Sequence[float], angles_deg: Sequence[float], *,
                                 rays: int = 50_000, seed: int = 1, chief_points: int = 61,
                                 num_pupil: int = 48) -> Dict[str, Any]:
    """The relative illumination at each field angle (the first 0) by three routes.

    - ``trace_3d``: `power_3d`'s power at each angle over its value on the axis, times J₀/J, J the image area per
      solid angle from the real chief ray (`area_jacobian` on ``chief_points`` angles, interpolated); with its
      noise.
    - ``optiland``: Optiland's ``RelativeIllumination`` on the lens with the apertures (its own normalisation,
      to its brightest field, put back to the axis).
    - ``cos4_vignetting``: cos⁴θ times `pupil_area_share` over its value on the axis.
    - ``pupil_energy``: `pupil_area_share` times cos θ (the beam's cross-section) over its value on the axis,
      times J₀/J: the 3D route's energy balance without its Fresnel losses or noise.

    Returns:
        ``{"angles_deg", "trace_3d", "trace_3d_sigma", "optiland", "cos4_vignetting", "pupil_energy",
        "area_share", "power",
        "jacobian", "transmission", "transmission_sigma"}``: ``transmission`` the axial power over the share of
        the beam the apertures pass (the 3D trace's Fresnel losses).

    Raises:
        ValueError: angles not increasing from 0, or what the routes raise.
    """
    a = [float(v) for v in angles_deg]
    if a[0] != 0.0 or any(y <= x for x, y in zip(a, a[1:])):
        raise ValueError("the angles must increase from 0")
    top = _top_deg(optic)
    dense = np.linspace(0.0, top, int(chief_points))
    J = np.interp(a, dense, area_jacobian(dense, chief_ray_heights(optic, dense)))
    p3 = [power_3d(optic, radii, v, rays=rays, seed=seed + i) for i, v in enumerate(a)]
    powers = [r["power"] for r in p3]
    ri3 = illumination_from_power([r["area"] for r in p3], J)
    rel_noise = [math.hypot(r["sigma"] / r["power"], p3[0]["sigma"] / p3[0]["power"]) for r in p3]
    sigma3 = [v * e for v, e in zip(ri3, rel_noise)]
    sigma3[0] = 0.0
    share = pupil_area_share(optic, radii, a)
    c4v = [cos4(v) * s / share[0] for v, s in zip(a, share)]
    energy = illumination_from_power([s * math.cos(math.radians(v)) for v, s in zip(a, share)], J)
    opt_vals = _optiland_ri(with_apertures(optic, radii), a, top, num_pupil)
    epd = float(optic.paraxial.EPD())
    passed_share = share[0] * math.pi * epd * epd / 4.0 / p3[0]["beam_area"]
    t = powers[0] / passed_share
    return {"angles_deg": a, "trace_3d": ri3, "trace_3d_sigma": sigma3, "optiland": opt_vals,
            "cos4_vignetting": c4v, "pupil_energy": energy, "area_share": share, "power": powers, "jacobian": [float(v) for v in J],
            "transmission": t, "transmission_sigma": p3[0]["sigma"] / passed_share}


def _optiland_ri(optic: Any, angles: Sequence[float], top: float, num_pupil: int) -> List[float]:
    """Optiland's relative illumination at the angles, over its value on the axis: its direction-cosine area
    (`RelativeIllumination._irradiance`) at exactly those fields."""
    import optiland.backend as be  # noqa: PLC0415
    from optiland.analysis import RelativeIllumination  # noqa: PLC0415
    ri = RelativeIllumination(optic, wavelengths="primary", num_fields=2, num_pupil=int(num_pupil))
    e, _ = ri._irradiance(be.array([v / top for v in angles]), float(optic.primary_wavelength))
    got = _np(e)
    return [float(x / got[0]) for x in got]


# --- the share of a gate's étendue a lens accepts (C-LIGHT-05) ---------------------------------------------------

#: Gate heights read, as fractions of the half field.
GATE_FRACTIONS = (0.0, 0.5, 0.7, 0.85, 1.0)


@dataclass(frozen=True)
class AcceptedEtendue:
    """The share of a gate's étendue a lens accepts (`accepted_etendue`).

    Attributes:
        as_given: The gate's own tilt.
        telecentric: The gate's cones parallel to the axis.
        field_lens: The best tilt (the gate's cones turned by an ideal field lens made for this lens).
        field_lens_tilt_per_mm: That tilt, radial direction cosine per mm of gate height, in the gate's frame.
        edge_over_centre: The telecentric share at the gate's edge over its centre.
        heights_mm: The gate heights read.
        shares: The share at each height, as given.
        lens_cone: The lens's cone area at each height over the gate's (how much it takes, wherever it points).
    """

    as_given: float
    telecentric: float
    field_lens: float
    field_lens_tilt_per_mm: float
    edge_over_centre: float
    heights_mm: Tuple[float, ...]
    shares: Tuple[float, ...]
    lens_cone: Tuple[float, ...]


def _lens_cone(optic: Any, angle_deg: float, top: float, wavelength_um: float, grid: int,
               radii: Optional[Sequence[float]]):
    g = np.linspace(-1.0, 1.0, grid)
    X, Y = np.meshgrid(g, g, indexing="ij")
    r = optic.trace_generic(np.zeros(grid * grid), np.full(grid * grid, angle_deg / top), X.ravel(), Y.ravel(),
                            wavelength_um)
    L, M, y = (_np(q).reshape(grid, grid) for q in (r.L, r.M, r.y))
    ok = (X ** 2 + Y ** 2 <= 1.0) & np.isfinite(L) & np.isfinite(M)
    if radii is not None:
        s = optic.surfaces
        sx = np.asarray(_np(s.x)).reshape(s.num_surfaces, -1)
        sy = np.asarray(_np(s.y)).reshape(s.num_surfaces, -1)
        for k, a in enumerate(radii, start=1):
            if a:
                ok &= (np.hypot(sx[k], sy[k]) <= a * (1 + 1e-9)).reshape(grid, grid)
    d = g[1] - g[0]
    J = np.abs(np.gradient(L, d, axis=0) * np.gradient(M, d, axis=1)
               - np.gradient(L, d, axis=1) * np.gradient(M, d, axis=0)) * d * d
    ok &= np.isfinite(J)
    return L, M, ok, J, float(y[grid // 2, grid // 2])


def accepted_etendue(optic: Any, gate: Any, *, half_field_deg: Optional[float] = None,
                     fractions: Sequence[float] = GATE_FRACTIONS, grid: int = 41,
                     wavelength_um: Optional[float] = None, radii: Optional[Sequence[float]] = None,
                     tilts: int = 81) -> AcceptedEtendue:
    """The share of ``gate``'s étendue (a core `Gate`) that ``optic`` accepts (the module docstring).

    Args:
        optic: An Optiland lens, object at infinity, fields as angles; its image is the gate.
        gate: The gate: its cone's n sin θ and its tilt are used; its heights are the lens's chief-ray heights
            at ``fractions`` of ``half_field_deg`` (default the lens's largest field).
        grid: Rays across the pupil (``grid`` × ``grid``).
        radii: Clear radii, one per surface, to cut the rays (vignetting); none by default.
        tilts: Tilts tried for the field-lens reading, the gate's edge cone centre from −0.4 to 0.4.

    Raises:
        ValueError: an object at a finite distance, a grid under 11, or not one radius per surface.
    """
    top = _top_deg(optic)
    if grid < 11:
        raise ValueError(f"the grid needs at least 11 rays across, got {grid}")
    if radii is not None:
        _check_radii(optic, radii)
    hf = top if half_field_deg is None else float(half_field_deg)
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    cones = [_lens_cone(optic, f * hf, top, w, grid, radii) for f in fractions]
    h = np.array([c[4] for c in cones])
    s = float(gate.sin_cone) / float(gate.n)
    disc = math.pi * s * s
    edge = float(np.abs(h).max()) or 1.0
    fine = np.linspace(0.0, float(np.abs(h).max()), 200)

    def taken(tilt: float):
        # the gate's cone centre, tilt x height in the gate's frame, is -tilt x y in the lens's (held backwards)
        t = []
        for (L, M, ok, J, y) in cones:
            inside = ok & (L ** 2 + (M + tilt * y / gate.n) ** 2 <= s * s)
            t.append(float(J[inside].sum() / disc))
        order = np.argsort(np.abs(h))
        if fine[-1] == 0.0:
            return t[0], t, 1.0
        avg = float((np.interp(fine, np.abs(h)[order], np.array(t)[order]) * fine).sum() / fine.sum())
        return avg, t, t[int(np.argmax(np.abs(h)))] / max(t[int(np.argmin(np.abs(h)))], 1e-12)

    given, shares, _ = taken(float(gate.tilt_per_mm))
    tele, _, ratio = taken(0.0)
    best = max(((taken(k / edge)[0], k / edge) for k in np.linspace(-0.4, 0.4, tilts)), key=lambda v: v[0])
    lens_cone = tuple(float(J[ok].sum() / disc) for (L, M, ok, J, y) in cones)
    return AcceptedEtendue(as_given=given, telecentric=tele, field_lens=max(best[0], given, tele),
                           field_lens_tilt_per_mm=best[1] if best[0] >= max(given, tele) else
                           (float(gate.tilt_per_mm) if given >= tele else 0.0),
                           edge_over_centre=ratio, heights_mm=tuple(float(v) for v in h),
                           shares=tuple(shares), lens_cone=lens_cone)
