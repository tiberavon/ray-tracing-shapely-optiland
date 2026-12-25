"""
Python-specific module: lens_zoom -- a zoom lens as Optiland configurations, its positions solved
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
PYTHON-SPECIFIC MODULE: zoom lenses (Sasián, *Introduction to Lens Design*, chapter 18)
===============================================================================
A zoom is one lens in several configurations, each with its moving gaps set so
that the lens has the focal length asked for and its image at focus:

- `zoom_position(optic, gap, back, focal_length)`: a copy of the lens with the
  gap after surface ``gap`` solved for the focal length (the variator) and
  the gap after surface ``back`` set for the image at paraxial focus (the
  compensator); the field angle set for a given image height if asked.
- `zoom(optic, gap, back, focal_lengths)`: the positions as Optiland's
  `MultiConfiguration`, with their cam table (`cam_table`): each gap, the
  track, the first vertex's place from the image.
- `groups_of(optic, gap)`: the lens before and after the gap as the core's
  thick `zoom.Group`s, for the first-order layout (`zoom.two_group_position`).
- `rms_across_field(optic, shares)`: the polychromatic RMS spot radius at
  field shares, for comparing positions (Fig. 18.5).
- `listing_optic(listing, position)`: a zoom listing as a book prints it
  (the core's `zoom.ZoomListing`, Kidger's *Intermediate Optical Design*,
  chapter 9) built at one of its positions as its own Optiland lens, the
  position's spaces and object distance set; `listing_optics` every
  position. The first-order checks stay on the record; the lenses are for
  real rays.

The image plane does not move: the lens's last gap is the image distance, and
the front groups move with the gaps.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.zoom import Group, ZoomListing


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.asarray(be.to_numpy(x), dtype=float).ravel()[0])


def _efl(optic: Any) -> float:
    return _f(optic.paraxial.f2())


def _thickness(optic: Any, s: int) -> float:
    return _f(optic.surfaces.surfaces[s].thickness)


def _check_gaps(optic: Any, gap: int, back: int) -> None:
    k = optic.surfaces.num_surfaces - 2
    if not (1 <= gap < back <= k):
        raise ValueError(f"the moving gaps are after surfaces 1 <= gap < back <= {k}, got gap={gap}, back={back}")
    if back != k:
        raise ValueError(f"the compensator is the image distance, the gap after the last surface ({k}), got {back}")


def set_field_angles(optic: Any, angles_deg: Sequence[float]) -> None:
    """Replace the lens's field angles (degrees) in place."""
    while optic.fields.num_fields:
        optic.fields.remove(optic.fields.num_fields - 1)
    for a in angles_deg:
        optic.add_field(y=float(a))


def zoom_position(optic: Any, gap: int, back: int, focal_length: float, *, image_height: Optional[float] = None,
                  field_shares: Sequence[float] = (0.0, 0.7, 1.0), f_number: Optional[float] = None,
                  bracket: Sequence[float] = (0.01, 1000.0)) -> Any:
    """A copy of ``optic`` at ``focal_length``: the thickness after surface ``gap`` solved for it, the thickness
    after surface ``back`` (the last) set for the image at paraxial focus; with ``image_height``, the fields at
    ``field_shares`` of the angle that reaches it (tan θ = h/f); with ``f_number``, the entrance pupil f/N.

    Raises:
        ValueError: gaps not as described, or no gap in ``bracket`` gives the focal length.
    """
    from scipy.optimize import brentq  # noqa: PLC0415
    _check_gaps(optic, gap, back)
    out = copy.deepcopy(optic)

    def miss(t: float) -> float:
        out.updater.set_thickness(float(t), gap)
        return _efl(out) - float(focal_length)
    lo, hi = (float(x) for x in bracket)
    grid = np.linspace(lo, hi, 400)
    vals = [miss(t) for t in grid]
    roots = [k for k in range(len(grid) - 1) if np.sign(vals[k]) != np.sign(vals[k + 1])
             and abs(vals[k] - vals[k + 1]) < 0.5 * abs(focal_length)]
    if not roots:
        raise ValueError(f"no gap from {lo} to {hi} gives a focal length of {focal_length}")
    out.updater.set_thickness(brentq(miss, grid[roots[0]], grid[roots[0] + 1], xtol=1e-12), gap)
    if f_number is not None:
        out.set_aperture("EPD", float(focal_length) / float(f_number))
    out.updater.image_solve()
    if image_height is not None:
        full = math.degrees(math.atan(float(image_height) / float(focal_length)))
        set_field_angles(out, [s * full for s in field_shares])
    return out


def zoom(optic: Any, gap: int, back: int, focal_lengths: Sequence[float], **kwargs: Any) -> Any:
    """The lens at each focal length (`zoom_position`) as Optiland's `MultiConfiguration`, configuration ``k`` at
    ``focal_lengths[k]``."""
    from optiland.multiconfig import MultiConfiguration  # noqa: PLC0415
    positions = [zoom_position(optic, gap, back, f, **kwargs) for f in focal_lengths]
    mc = MultiConfiguration(positions[0])
    mc.configurations.extend(positions[1:])
    return mc


def cam_table(configurations: Sequence[Any], gap: int, back: int) -> List[Dict[str, float]]:
    """Each configuration's focal length, its two moving gaps, the track (first vertex to image) and the first
    vertex's place from the image (negative: in front of it)."""
    out = []
    for o in configurations:
        k = o.surfaces.num_surfaces - 2
        track = sum(_thickness(o, s) for s in range(1, k + 1))
        out.append({"focal_length": _efl(o), "gap": _thickness(o, gap), "back": _thickness(o, back), "track": track,
                    "first_from_image": -track})
    return out


def groups_of(optic: Any, gap: int, wavelength_um: Optional[float] = None) -> List[Group]:
    """The lens's surfaces before and after the gap after surface ``gap``, each as a thick group in air (the
    core's `zoom.Group`): a stop's plane between them is part of the group it lies in."""
    import optiland.backend as be  # noqa: PLC0415
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    s = optic.surfaces.surfaces
    n = [float(x) for x in np.asarray(be.to_numpy(optic.surfaces.n(w)), dtype=float).ravel()]
    k = len(s) - 2

    def group(a: int, b: int) -> Group:
        c = []
        for i in range(a, b + 1):
            r = _f(s[i].geometry.radius)
            c.append(0.0 if math.isinf(r) else 1.0 / r)
        return Group.from_surfaces(c, [_thickness(optic, i) for i in range(a, b)], n[a:b])
    return [group(1, gap), group(gap + 1, k)]


def rms_across_field(optic: Any, shares: Sequence[float], *, num_rings: int = 12) -> List[float]:
    """The RMS spot radius (mm) about the centroid, all the lens's wavelengths, at each field share."""
    from optiland.analysis import SpotDiagram  # noqa: PLC0415
    from optiland.fields import Field  # noqa: PLC0415,F401  (Optiland's fields are read through the optic)
    full = optic.fields.max_y_field
    out = []
    for share in shares:
        o = copy.deepcopy(optic)
        set_field_angles(o, [float(share) * _f(full)] if share else [0.0])
        sd = SpotDiagram(o, fields="all", wavelengths="all", num_rings=num_rings, distribution="hexapolar")
        xs, ys = [], []
        for per_wave in sd.data[0]:
            ok = np.isfinite(np.asarray(per_wave.x)) & np.isfinite(np.asarray(per_wave.y))
            xs.append(np.asarray(per_wave.x)[ok])
            ys.append(np.asarray(per_wave.y)[ok])
        x, y = np.concatenate(xs), np.concatenate(ys)
        out.append(float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))))
    return out


D_C_F_UM = (0.5876, 0.6563, 0.4861)


def listing_optic(listing: ZoomListing, position: int, *, fields: Sequence[float] = (0.0,),
                  wavelengths_um: Sequence[float] = D_C_F_UM, epd: Optional[float] = None,
                  glass: Optional[Any] = None) -> Any:
    """The listing at ``position`` as an Optiland lens: the position's spaces and object distance set, the image
    surface where the last space puts it.

    Args:
        fields: field angles (degrees) for an object at infinity, object heights for one at a finite distance.
        wavelengths_um: the first is the primary.
        epd: the entrance pupil's diameter; without it the stop's clear radius sets the aperture (Optiland's
            ``float_by_stop_size``).
        glass: ``glass(n, V)`` for a glass; by default an Abbe glass at n and V (`imaging.abbe_glass`), and an
            index alone (Optiland's ``IdealMaterial``) where V is 0 or not given.

    Raises:
        ValueError: a position the listing does not have, or neither ``epd`` nor a clear radius for the stop.
    """
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    from optiland.optic import Optic  # noqa: PLC0415

    from .imaging import abbe_glass  # noqa: PLC0415
    if not 0 <= position < len(listing.positions):
        raise ValueError(f"the listing has positions 0..{len(listing.positions) - 1}, got {position}")
    if epd is None and not listing.clear:
        raise ValueError("give epd, or clear radii for the stop to set the aperture")
    make = glass or abbe_glass
    t = listing.spaces(position)
    s0 = listing.position_object(position)
    finite = math.isfinite(s0)
    o = Optic()
    o.surfaces.add(index=0, radius=math.inf, thickness=s0 if finite else math.inf)
    for i, (r, n) in enumerate(zip(listing.radii, listing.indices), start=1):
        kw: Dict[str, Any] = dict(index=i, radius=float(r), thickness=float(t[i - 1]), is_stop=(i == listing.stop))
        v = float(listing.abbe[i - 1]) if listing.abbe else 0.0
        if float(n) != 1.0 or v:
            kw["material"] = make(float(n), v) if v else IdealMaterial(n=float(n))
        if i in listing.conics:
            kw["conic"] = float(listing.conics[i])
        if listing.aspherics.get(i):
            kw.update(surface_type="even_asphere", coefficients=[0.0] + [float(a) for a in listing.aspherics[i]])
        o.surfaces.add(**kw)
    o.surfaces.add(index=listing.surfaces + 1)
    if epd is None:
        o.set_aperture(aperture_type="float_by_stop_size", value=2.0 * float(listing.clear[listing.stop - 1]))
    else:
        o.set_aperture(aperture_type="EPD", value=float(epd))
    o.fields.set_type(field_type="object_height" if finite else "angle")
    for f in fields:
        o.fields.add(y=float(f))
    for k, w in enumerate(wavelengths_um):
        o.wavelengths.add(value=float(w), is_primary=(k == 0))
    return o


def listing_optics(listing: ZoomListing, **kwargs: Any) -> List[Any]:
    """The listing at every position (`listing_optic`)."""
    return [listing_optic(listing, k, **kwargs) for k in range(len(listing.positions))]


__all__ = ["D_C_F_UM", "cam_table", "groups_of", "listing_optic", "listing_optics", "rms_across_field",
           "set_field_angles", "zoom", "zoom_position"]
