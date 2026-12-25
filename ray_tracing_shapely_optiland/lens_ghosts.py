"""
Python-specific module: lens_ghosts -- a lens's two-bounce ghosts by three routes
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
PYTHON-SPECIFIC MODULE: ghosts (Sasián, *Introduction to Lens Design*, chapter 14)
===============================================================================
A lens's two-bounce ghosts, each reported with the route that found it:

- `first_order_table(optic)`: the core's paraxial ghost table (Table 14.1):
  each pair's ghost and ghost-pupil distances, F-number and blur on the image
  plane. Route ``"first order"``.
- `real_ghosts(optic)`: Optiland's `GhostAnalysis`, real rays along each
  sequenced ghost path: the reflectances, the share of rays that get through,
  the RMS radius on the image plane and the least-RMS focus. Route
  ``"sequential"``. The image plane reflects when given a reflectance. Each
  surface is given the glass's rim as its aperture (`with_rims`), as the 3D
  lens has: left to itself Optiland clips only at the stop, and a ghost beam
  that spreads past the glass is counted whole.
- `ghosts_3d(optic)`: the lens revolved and traced non-sequentially in 3D,
  every face splitting by Fresnel (polarisation-averaged, at the real angle):
  the rays that met two faces on the way back are sorted by the pair, their
  power against the direct image's and their RMS radius on the image plane.
  Route ``"3D"``. The image plane does not reflect in this route.
- `coated_reflectances(optic, layer_index)`: each air–glass face with one
  quarter-wave layer (Optiland's thin-film stack), for `real_ghosts`.

Pairs are numbered as the book's: the lens's surfaces 1..K (Optiland's
indices), the image plane K + 1; ``(first, second)``, ``first`` met first.
Distances are from the image plane, negative in front of it.

A ghost's power ``share`` is against the direct light on the image plane,
through the same faces: R_first·R_second, times each face between the two
crossed twice more (T²), times the rays that get through (the sequential
route), or as counted (3D).
===============================================================================
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.ghosts import (GhostLens, first_order_ghosts, fresnel_reflectance,
                                                                 ghost_share)

#: The route names a ghost is reported with.
ROUTES = ("first order", "sequential", "3D")

Pair = Tuple[int, int]


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.asarray(be.to_numpy(x), dtype=float).ravel()[0])


def _wavelength(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)


def _indices(optic: Any, w: float) -> List[float]:
    import optiland.backend as be  # noqa: PLC0415
    return [float(x) for x in np.asarray(be.to_numpy(optic.surfaces.n(w)), dtype=float).ravel()]


def _object_at_infinity(optic: Any) -> None:
    if not math.isinf(_f(optic.surfaces.surfaces[0].thickness)):
        raise ValueError("the ghost table is for an object at infinity: this lens's object is at a finite distance")


def ghost_lens(optic: Any, wavelength_um: Optional[float] = None) -> GhostLens:
    """The lens as the core's `GhostLens` at ``wavelength_um`` (the primary by default).

    Raises:
        ValueError: an object at a finite distance, or no stop.
    """
    _object_at_infinity(optic)
    s = optic.surfaces.surfaces
    n = _indices(optic, _wavelength(optic, wavelength_um))
    stops = [i for i in range(1, len(s) - 1) if s[i].is_stop]
    if not stops:
        raise ValueError("the lens has no stop")
    curv = []
    for i in range(1, len(s) - 1):
        r = _f(s[i].geometry.radius)
        curv.append(0.0 if math.isinf(r) else 1.0 / r)
    return GhostLens(tuple(curv), tuple(_f(s[i].thickness) for i in range(1, len(s) - 1)), tuple(n[:len(s) - 1]),
                     stops[0])


def first_order_table(optic: Any, *, image_reflects: bool = True,
                      wavelength_um: Optional[float] = None) -> Dict[Pair, Dict[str, Any]]:
    """Every pair's first-order ghost (Table 14.1): ``ghost_mm``, ``pupil_mm``, ``f_number``, ``blur_mm`` (the
    marginal ray's height on the image plane) and the ``route``. Keyed by ``(first, second)``."""
    epd = _f(optic.paraxial.EPD())
    return {(g.first, g.second): {"ghost_mm": g.ghost_mm, "pupil_mm": g.pupil_mm, "f_number": g.f_number,
                                  "blur_mm": g.blur_mm, "route": "first order"}
            for g in first_order_ghosts(ghost_lens(optic, wavelength_um), epd, image_reflects=image_reflects)}


def fresnel_reflectances(optic: Any, wavelength_um: Optional[float] = None) -> Dict[int, float]:
    """Each surface's uncoated reflectance at normal incidence (eq. 14.1), keyed by its number (1..K)."""
    n = _indices(optic, _wavelength(optic, wavelength_um))
    k = optic.surfaces.num_surfaces - 2
    return {i: fresnel_reflectance(n[i - 1], n[i]) for i in range(1, k + 1)}


def coated_reflectances(optic: Any, layer_index: float = 1.38, *, wavelength_um: Optional[float] = None,
                        design_um: Optional[float] = None) -> Dict[int, float]:
    """Each surface's reflectance at normal incidence with one quarter-wave layer of index ``layer_index`` (MgF2
    by default) at ``design_um`` on every face between air and glass (Optiland's thin-film stack); a face
    between two glasses is left bare. Keyed by surface number."""
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    from optiland.thin_film import ThinFilmStack  # noqa: PLC0415
    w = _wavelength(optic, wavelength_um)
    ref = w if design_um is None else float(design_um)
    n = _indices(optic, w)
    out = {}
    for i in range(1, len(n)):
        a, b = n[i - 1], n[i]
        if a == b:
            out[i] = 0.0
        elif min(a, b) == 1.0:
            tf = ThinFilmStack(incident_material=IdealMaterial(1.0), substrate_material=IdealMaterial(max(a, b)),
                               reference_wl_um=ref)
            tf.add_layer_qwot(IdealMaterial(float(layer_index)))
            out[i] = _f(tf.reflectance(w, 0.0, "u"))
        else:
            out[i] = fresnel_reflectance(a, b)
    return out


def with_rims(optic: Any, *, wavelength_um: Optional[float] = None) -> Any:
    """A copy of the lens with each surface clipped at its glass's rim: the semi-diameters of its section
    (`lens_section.section_of`, the rims the 2D and 3D lenses have), the stop's at the stop's."""
    import copy  # noqa: PLC0415
    from optiland.physical_apertures import RadialAperture  # noqa: PLC0415
    from .lens_section import section_of  # noqa: PLC0415
    out = copy.deepcopy(optic)
    for k, h in enumerate(section_of(optic, wavelength_um=wavelength_um).semi_diameters, start=1):
        out.surfaces.surfaces[k].aperture = RadialAperture(float(h))
    return out


def real_ghosts(optic: Any, *, field: Tuple[float, float] = (0.0, 0.0), reflectances: Optional[Dict[int, float]] = None,
                image_reflectance: Optional[float] = None, rims: bool = True, num_rings: int = 32,
                wavelength_um: Optional[float] = None) -> Dict[Pair, Dict[str, Any]]:
    """Every pair's ghost by Optiland's `GhostAnalysis` (real rays along each sequenced path).

    Args:
        reflectances: each surface's reflectance by number; uncoated Fresnel at normal incidence by default.
        image_reflectance: the image plane's (a sensor's): its pairs are added.
        rims: clip each surface at its glass's rim (`with_rims`); False leaves the lens's own apertures.

    Returns:
        Keyed by ``(first, second)``: ``reflectance`` (the product), ``transmitted`` (the share of rays that reach
        the image along the path), ``share`` (against the direct light, `ghost_share` times ``transmitted``),
        ``rms_mm`` on the image plane, ``focus_mm`` (the least-RMS plane, from the image plane), ``route``.
    """
    from optiland.analysis import GhostAnalysis  # noqa: PLC0415
    w = _wavelength(optic, wavelength_um)
    r = dict(fresnel_reflectances(optic, w) if reflectances is None else reflectances)
    k = optic.surfaces.num_surfaces - 2
    if image_reflectance is not None:
        r[k + 1] = float(image_reflectance)
    lens = with_rims(optic, wavelength_um=w) if rims else optic
    d = GhostAnalysis(lens, field=field, wavelength=w, num_rings=num_rings, reflectance=r).data
    rr = [r.get(i, 0.0) for i in range(1, k + 2)]
    out = {}
    for m, (i, j) in enumerate(d["surfaces"]):
        transmitted = _f(d["transmitted_fraction"][m])
        out[(int(j), int(i))] = {"reflectance": _f(d["reflectance"][m]), "transmitted": transmitted,
                                 "share": ghost_share(rr, [1.0 - x for x in rr], int(j), int(i)) * transmitted,
                                 "rms_mm": _f(d["rms_radius"][m]), "focus_mm": _f(d["focus_shift"][m]),
                                 "route": "sequential"}
    return out


def _glass_faces(optic: Any, w: float) -> Dict[str, int]:
    """The 3D faces (``E1.S1``, ...) by surface number: each glass between air spaces, as the section names them.

    Raises:
        ValueError: two glasses in a row (a cemented face: one face shared by two solids).
    """
    n = _indices(optic, w)
    faces, e = {}, 0
    for i in range(1, len(n) - 1):
        inside, after = n[i - 1] != 1.0, n[i] != 1.0
        if inside and after:
            raise ValueError(f"surface {i} joins two glasses: the 3D route takes lenses of singlets in air")
        if after:
            e += 1
            faces[f"E{e}.S1"] = i
        elif inside:
            faces[f"E{e}.S2"] = i
    return faces


def _decode(seq: Sequence[int], faces: Sequence[int]) -> Optional[Pair]:
    """The pair of a face sequence that is a two-bounce ghost going on to the image, or None."""
    turns = [k for k in range(1, len(seq) - 1) if (seq[k + 1] - seq[k]) * (seq[k] - seq[k - 1]) < 0]
    if len(turns) != 2:
        return None
    j, i = seq[turns[0]], seq[turns[1]]
    expect = ([f for f in faces if f <= j] + [f for f in reversed(faces) if i <= f < j] + [f for f in faces if f > i])
    return (j, i) if list(seq) == expect else None


def ghosts_3d(optic: Any, *, field: float = 0.0, rays: int = 200_000, traces: int = 1, seed: int = 1,
              wavelength_um: Optional[float] = None) -> Dict[str, Any]:
    """The lens's two-bounce ghosts by the 3D trace: the section revolved (`lens_section.lit_section`, the beam
    the lens's own at ``field``), traced ``traces`` times with ``rays`` each, every face splitting by Fresnel.

    Returns:
        ``ghosts``: keyed by ``(first, second)``, ``rays``, ``share`` (its power against the direct light's on the
        image plane), ``sigma`` (the share's counting noise), ``rms_mm`` on the image plane, ``route``;
        ``direct_rays``; ``other_share`` (light that met a face twice and is no two-bounce ghost reaching the
        image: odd ghosts, higher orders, reflections off a rim or the stop), ``rays`` in all.

    Raises:
        ValueError: a cemented face, or an object at a finite distance.
    """
    from .blocks import to_3d, trace_3d  # noqa: PLC0415
    from .lens_section import lit_section  # noqa: PLC0415
    _object_at_infinity(optic)
    w = _wavelength(optic, wavelength_um)
    names = _glass_faces(optic, w)
    order = sorted(names.values())
    s3 = to_3d(lit_section(optic, [field], wavelength_um=w), "revolve")
    det = s3.detectors["image"]
    x_im = float(det.p1["x"])
    y0 = 0.5 * (float(det.p1["y"]) + float(det.p2["y"]))
    hits: Dict[Pair, List[Tuple[float, float, float]]] = defaultdict(list)
    direct, other = 0.0, 0.0
    n_direct, total = 0, 0
    for t in range(traces):
        tr = trace_3d(s3, rays=rays, seed=seed + t)
        for r in tr.trace.records:
            total += 1
            f = [x for x in r.faces if x]
            flux = float(np.ravel(r.flux)[0])
            if len(set(f)) == len(f):
                if [names.get(x) for x in f] == order and r.end == "escaped":
                    direct += flux
                    n_direct += 1
                continue
            pair = _decode([names[x] for x in f], order) if all(x in names for x in f) else None
            d = np.asarray(r.directions[-1], float)
            if pair is None or r.end != "escaped" or not d[0] > 0.0:
                other += flux
                continue
            p = np.asarray(r.points[-1], float)
            q = p + d * (x_im - p[0]) / d[0]                    # world (x, y, z): x along the axis, z the scene's y
            hits[pair].append((float(q[2]) - y0, float(q[1]), flux))
    if not direct > 0.0:
        raise ValueError("no direct light reached the image plane in 3D")
    ghosts = {}
    for pair, v in sorted(hits.items(), reverse=True):
        a = np.array(v)
        wsum = float(a[:, 2].sum())
        cy, cz = (float((a[:, 2] * a[:, c]).sum() / wsum) for c in (0, 1))
        rms = math.sqrt(float((a[:, 2] * ((a[:, 0] - cy) ** 2 + (a[:, 1] - cz) ** 2)).sum() / wsum))
        share = wsum / direct
        ghosts[pair] = {"rays": len(v), "share": share, "sigma": share / math.sqrt(len(v)), "rms_mm": rms,
                        "route": "3D"}
    return {"ghosts": ghosts, "direct_rays": n_direct, "other_share": other / direct, "rays": total}


def ghost_rows(first: Dict[Pair, Dict[str, Any]], sequential: Dict[Pair, Dict[str, Any]],
               three_d: Optional[Dict[Pair, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The routes' results side by side, one row per pair any route found, each value named with its route
    (None where the route did not look: the image plane's pairs in 3D)."""
    three_d = three_d or {}
    out = []
    for pair in sorted(set(first) | set(sequential) | set(three_d), key=lambda p: (p[0], p[1])):
        a, b, c = first.get(pair), sequential.get(pair), three_d.get(pair)
        out.append({"pair": f"{pair[0]}-{pair[1]}",
                    "first order": None if a is None else {k: a[k] for k in ("ghost_mm", "pupil_mm", "f_number",
                                                                             "blur_mm")},
                    "sequential": None if b is None else {k: b[k] for k in ("share", "rms_mm", "focus_mm",
                                                                            "transmitted")},
                    "3D": None if c is None else {k: c[k] for k in ("share", "sigma", "rms_mm", "rays")}})
    return out


__all__: List[str] = ["ROUTES", "coated_reflectances", "first_order_table", "fresnel_reflectances", "ghost_lens",
                      "ghost_rows", "ghosts_3d", "real_ghosts", "with_rims"]
