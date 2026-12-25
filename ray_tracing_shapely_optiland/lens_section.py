"""
Python-specific module: lens_section -- an Optiland lens as a section in the 2D scene, and the two traces compared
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
A sequential lens in the 2D scene
===============================================================================
`section_of(optic)` reads a lens's surfaces off an Optiland ``Optic`` as the
core's `LensSection`: each radius, each thickness, each medium's index at one
wavelength (the primary by default), and each surface's semi-diameter, the
highest a real ray of the lens's fields reaches there (the fields' vignetting
applied), with a margin. The stop's opening is the height its rays reach.

`compare_section(optic)` traces the same meridional rays both ways: Optiland's
sequential trace, and the 2D scene's, each ray alone (`LensSection.trace`),
from where Optiland's ray stands just before the first surface. It compares
their heights on the image plane. The two traces are different code: the 2D
one finds each ray's crossing with each glass's outline, refracts by Snell's
law in the plane, and merges a cemented face from two glasses' coincident
faces. Agreement to `TOLERANCE_MM`, 10 nm, is what is asked. Where every face
is drawn as it is, the two agree to about 10⁻¹³ mm; a face all but flat is laid
flat in 2D (`LensSection.flattened`), and moves the image by a few 10⁻⁶ mm.

A sequential trace has no edges: an optimised lens may send rays through an
element above the height where its faces cross, or through two glasses where
the air between them has closed. In 2D such a glass is cut where its edge is
still positive (`LensSection.fitted`) and the comparison names it (`clipped`);
a ray that passes above the cut meets the rim and is stopped in 2D only, so the
comparison does not agree. With no ray above the cut it still can.

**A group moved** (`group_offsets`, `moved_optic`). A group of glasses (a
singlet, or glasses cemented) is decentred and tilted in the lens as one rigid
piece: each of its surfaces' coordinate systems turned about the group's pivot
(halfway between its first and last vertices) and moved across the axis, in
the meridional plane. The section reads the offsets back from those coordinate
systems and moves its glasses alike (`LensSection.offsets`); its rims and stop
are the lens's on the axis, as a moved glass keeps its own rims. The two traces
then agree as they do on the axis.

**Conics, aspheres and mirrors.** A conic or even-asphere face (Optiland's
``k`` and ``coefficients``) is the 2D glass's exact curve; a mirror is a
`ConicMirror`, its conic exact. A mirror that the light comes back through
after a later one (a Ritchey-Chrétien's primary) gets a hole as wide as the
rays coming back, with a margin (`HOLE_MARGIN`). Sequential tracing has no
obscuration; the 2D scene has: a ray that crosses another surface's plane
inside its glass or mirror on its way (the secondary, on the way in), or that
meets a mirror inside its hole, is ``obscured`` and is not compared. A plane
mirror, an aspheric mirror, or glass after an odd number of mirrors has no 2D
section here.

**Traced, beside the lens's own tables** (`traced_section`). The lit section
is run by the 2D simulator, every split kept (each face reflects a little,
and a ray can be totally reflected), and the run goes into its own agent
context, named after the lens. Its database gains three tables: each face of
the scene as the lens's surface (`surface_map`), each segment's end on one
(`surface_hits`), and each ray that reached the image with the surfaces it met
and where it was reflected (`image_paths`). The questions a sequential trace
cannot see are asked there: ghost paths, the rim or stop that stops a ray,
light that passes beside the lens, total internal reflection. With the
record's clear semi-diameters the rims are the lens's own; an ``overfill``
above 1 lights more than the lens's pupil, so they and the stop have light to
stop. It holds only meridional rays: nothing sagittal, so no astigmatism's S
focus, no sagittal coma, no MTF in S, no skew ray.
===============================================================================
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.section import LensSection

#: How far apart the two traces' image heights may be, in mm.
TOLERANCE_MM = 1e-5
#: The glasses' semi-diameters over the highest ray; the stop's opening is the highest ray, by a hair.
GLASS_MARGIN, STOP_MARGIN = 1.02, 1.0 + 1e-6
#: A mirror's hole over the highest ray that comes back through it.
HOLE_MARGIN = 1.02
#: The pupil coordinates compared, by default.
PUPIL = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _np(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.ravel(be.to_numpy(x))


def _primary(optic: Any) -> float:
    return float(optic.primary_wavelength)


def _field_scale(optic: Any) -> float:
    return float(max(abs(f.y) for f in optic.fields.fields) or 1.0)


def _trace(optic: Any, Hy: float, Py: float, wavelength_um: float, Px: float = 0.0) -> Dict[str, np.ndarray]:
    optic.trace_generic(0.0, float(Hy), float(Px), float(Py), float(wavelength_um))
    s = optic.surfaces
    return {"x": _np(s.x), "y": _np(s.y), "z": _np(s.z), "L": _np(s.L), "M": _np(s.M), "N": _np(s.N)}


def _heights(optic: Any, wavelength_um: float) -> np.ndarray:
    """Each surface's highest real ray over its field (21 heights from the axis to the edge, the vignetting
    interpolated between the lens's fields), pupil top, bottom and centre. The lens's own fields are not enough:
    on a curved stop surface, a ray between two of them can stand higher than either's."""
    top = np.zeros(optic.surfaces.num_surfaces)
    for Hy in np.linspace(0.0, 1.0, 21):
        for Py in (-1.0, 0.0, 1.0):
            y = _trace(optic, float(Hy), Py, wavelength_um)["y"]
            if np.all(np.isfinite(y)):
                top = np.maximum(top, np.abs(y))
    return top


#: How far a group's surfaces may stand from one rigid motion of the group, in mm (radians for a turn).
RIGID_TOL = 1e-9


def _scalar(x: Any) -> float:
    return float(_np(x)[0])


def nominal_vertices(optic: Any) -> List[float]:
    """Each surface's vertex along the axis as its thicknesses lay it out (surface 1 at 0, the object's at -inf):
    where it stands with no group moved."""
    s = optic.surfaces
    out, z = [-math.inf, 0.0], 0.0
    for k in range(1, s.num_surfaces - 1):
        z += _scalar(s[k].thickness)
        out.append(z)
    return out


def glass_groups(optic: Any) -> List[List[int]]:
    """The lens's groups of glasses, by surface (from 1): a singlet's two surfaces, a cemented doublet's three."""
    s, w = optic.surfaces, _primary(optic)
    out: List[List[int]] = []
    for k in range(1, s.num_surfaces - 1):
        if abs(_scalar(s[k].material_post.n(w)) - 1.0) < 1e-9:
            continue
        if out and out[-1][-1] == k:
            out[-1].append(k + 1)
        else:
            out.append([k, k + 1])
    return out


def _pivot(z: Sequence[float], group: Sequence[int]) -> float:
    return 0.5 * (z[group[0]] + z[group[-1]])


def group_offsets(optic: Any) -> List[Tuple[float, float]]:
    """Each group's ``(decenter, tilt_deg)`` as its surfaces' coordinate systems give it, in the section's terms
    (`LensSection.offsets`): decenter positive on the right of the light (Optiland's -y), tilt counter-clockwise
    in the section (Optiland's -rx).

    Raises:
        ValueError: A surface moved out of the meridional plane (x, ry or rz), a group's surfaces not moved as one
            rigid piece, or a surface outside the groups (an air surface, the image) moved.
    """
    s, z = optic.surfaces, nominal_vertices(optic)
    groups = glass_groups(optic)
    grouped = {k for g in groups for k in g}
    for k in range(1, s.num_surfaces):
        cs = s[k].geometry.cs
        if any(abs(_scalar(getattr(cs, a))) > RIGID_TOL for a in ("x", "ry", "rz")):
            raise ValueError(f"surface {k} is moved out of the meridional plane (x, ry or rz): a section shows "
                             "decenters and tilts in its plane only")
        if k not in grouped and (abs(_scalar(cs.y)) > RIGID_TOL or abs(_scalar(cs.rx)) > RIGID_TOL
                                 or abs(_scalar(cs.z) - z[k]) > RIGID_TOL):
            raise ValueError(f"surface {k} is moved, and is in no group of glasses: a section moves glasses only")
    out = []
    for g, group in enumerate(groups, start=1):
        zp = _pivot(z, group)
        turn = -_scalar(s[group[0]].geometry.cs.rx)
        c, si = math.cos(turn), math.sin(turn)
        d = (z[group[0]] - zp) * si - _scalar(s[group[0]].geometry.cs.y)
        for k in group:
            cs = s[k].geometry.cs
            want = (zp + (z[k] - zp) * c, (z[k] - zp) * si - d, -turn)
            got = (_scalar(cs.z), _scalar(cs.y), _scalar(cs.rx))
            if max(abs(a - b) for a, b in zip(want, got)) > RIGID_TOL:
                raise ValueError(f"group {g} (surfaces {group[0]}..{group[-1]}): its surfaces are not moved as one "
                                 "rigid piece")
        out.append((float(d) + 0.0, math.degrees(turn) + 0.0))   # + 0.0: no -0.0
    return out


def moved_optic(optic: Any, offsets: Sequence[Tuple[float, float]]) -> Any:
    """A copy of the lens with each group moved by its ``(decenter, tilt_deg)`` (`group_offsets`'s terms): every
    surface of the group turned about the group's pivot and moved across the axis together. Zero offsets put the
    group back on the axis.

    Raises:
        ValueError: Not one offset per group, or a tilt not within ±90°.
    """
    groups = glass_groups(optic)
    if len(offsets) != len(groups):
        raise ValueError(f"one (decenter, tilt_deg) per group of glasses: {len(groups)} groups, {len(offsets)} given")
    out = copy.deepcopy(optic)
    s, z = out.surfaces, nominal_vertices(out)
    for group, (d, tilt) in zip(groups, offsets):
        if not (math.isfinite(d) and math.isfinite(tilt) and abs(tilt) < 90.0):
            raise ValueError(f"offsets are finite and the tilt within ±90°, got ({d}, {tilt})")
        zp, turn = _pivot(z, group), math.radians(float(tilt))
        for k in group:
            cs = s[k].geometry.cs
            cs.z = zp + (z[k] - zp) * math.cos(turn)
            cs.y = (z[k] - zp) * math.sin(turn) - float(d)
            cs.rx = -turn
    return out


def _on_axis(optic: Any) -> Any:
    """The lens itself if no group is moved, else a copy with every group back on the axis."""
    offsets = group_offsets(optic)
    return moved_optic(optic, [(0.0, 0.0)] * len(offsets)) if any(o != (0.0, 0.0) for o in offsets) else optic


def _is_mirror(surf: Any) -> bool:
    model = getattr(surf, "interaction_model", None)
    return bool(getattr(surf, "is_reflective", False) or getattr(model, "is_reflective", False))


def _face(surf: Any, k: int) -> Tuple[float, float, Tuple[float, ...]]:
    """A surface's radius, conic constant and even-asphere coefficients (from r²)."""
    g = surf.geometry
    kind = type(g).__name__
    if kind == "Plane":
        return math.inf, 0.0, ()
    if kind not in ("StandardGeometry", "EvenAsphere"):
        raise ValueError(f"surface {k} is a {kind}: a section holds spheres, planes, conics and even aspheres")
    radius = float(_np(g.radius)[0])
    conic = float(_np(getattr(g, "k", 0.0) or 0.0)[0])
    coeffs = tuple(float(_np(c)[0]) for c in getattr(g, "coefficients", ())) if kind == "EvenAsphere" else ()
    while coeffs and coeffs[-1] == 0.0:
        coeffs = coeffs[:-1]
    return radius, conic, coeffs


def _ray_paths(optic: Any, w: float) -> List[Dict[str, np.ndarray]]:
    """The real rays `_heights` reads, each whole."""
    out = []
    for Hy in np.linspace(0.0, 1.0, 21):
        for Py in (-1.0, -0.5, 0.0, 0.5, 1.0):
            r = _trace(optic, float(Hy), Py, w)
            if np.all(np.isfinite(r["y"])):
                out.append(r)
    return out


def _holes(optic: Any, w: float, mirrors: Sequence[int], z: Sequence[float]) -> List[float]:
    """For each mirror (surfaces from 1), the highest a ray stands where it crosses the mirror's plane on a later
    leg (after the mirror, between two other surfaces), times `HOLE_MARGIN`; 0 if none crosses it."""
    paths = _ray_paths(optic, w)
    n = optic.surfaces.num_surfaces
    out = []
    for m in mirrors:
        top = 0.0
        for r in paths:
            zz = r["z"]
            for a in range(m + 1, n - 1):
                za, zb = float(zz[a]), float(zz[a + 1])
                if (za - z[m]) * (zb - z[m]) < 0.0:
                    t = (z[m] - za) / (zb - za)
                    top = max(top, abs(float(r["y"][a] + t * (r["y"][a + 1] - r["y"][a]))))
        out.append(top * HOLE_MARGIN)
    return out


def _as_drawn(optic: Any, w: float, position=(0.0, 0.0)) -> LensSection:
    """The section before fitting: each surface's semi-diameter from the lens's rays, each mirror's hole from the
    rays that come back through it.

    Raises:
        ValueError: A surface that is not a sphere, a plane, a conic or an even asphere; a mirror the section
            cannot lay out (`LensSection`); or a surface no ray of the lens reaches.
    """
    s = optic.surfaces
    z = nominal_vertices(optic)
    top = _heights(optic, w)
    stop = int(s.stop_index)
    radii, thick, index, semi, conics, aspherics, mirrors = [], [], [], [], [], [], []
    for k in range(1, s.num_surfaces - 1):
        surf = s[k]
        radius, conic, coeffs = _face(surf, k)
        if _is_mirror(surf):
            mirrors.append(k)
        if not top[k] > 0.0:
            raise ValueError(f"surface {k}: no ray of the lens reaches it")
        radii.append(radius)
        conics.append(conic)
        aspherics.append(coeffs)
        thick.append(float(z[k + 1] - z[k]))
        n = 1.0 if _is_mirror(surf) else float(_np(surf.material_post.n(w))[0])
        index.append(1.0 if abs(n - 1.0) < 1e-9 else n)
        semi.append(float(top[k]) * (STOP_MARGIN if k == stop else GLASS_MARGIN))
    holes = _holes(optic, w, mirrors, z) if mirrors else []
    sec = LensSection(tuple(radii), tuple(thick), tuple(index), tuple(semi), stop,
                      (float(position[0]), float(position[1])),
                      conics=tuple(conics) if any(conics) else (),
                      aspherics=tuple(aspherics) if any(aspherics) else (), mirrors=tuple(mirrors),
                      holes=tuple(holes) if any(holes) else ())
    return _stop_opened(optic, sec, w)


def _stop_opened(optic: Any, sec: LensSection, w: float) -> LensSection:
    """The section with the stop's opening the highest its rays stand where its blockers do (`stop_plane`), in
    front of a curved stop surface, not on it."""
    k = sec.stop - 1
    if math.isinf(sec.radii[k]) or sec.is_mirror(k):
        return sec
    z1 = nominal_vertices(optic)[1]
    for _ in range(2):                                # the plane moves a little with the opening it bounds
        x = sec.stop_plane() - sec.position[0]
        top = 0.0
        for Hy in np.linspace(0.0, 1.0, 21):
            for Py in (-1.0, 1.0):
                r = _trace(optic, float(Hy), Py, w)
                y, z, m, n = r["y"][k + 1], r["z"][k + 1] - z1, r["M"][k], r["N"][k]
                if np.isfinite(y):
                    top = max(top, abs(float(y + (x - z) * m / n)))
        semi = list(sec.semi_diameters)
        semi[k] = max(semi[k], top * STOP_MARGIN)
        sec = replace(sec, semi_diameters=tuple(semi))
    return sec


def obscured(sec: LensSection, r: Dict[str, np.ndarray], z1: float) -> bool:
    """Whether an Optiland ray (`_trace`'s arrays) is obscured in the section: on some leg it crosses the plane
    of a surface it is not going to or coming from inside that surface's glass or mirror (between its hole and
    its rim), or it meets a mirror inside its hole. The first leg starts where the ray stands before surface 1."""
    xs = sec.vertices
    zz = [float(v) - z1 + sec.position[0] for v in r["z"][1:-1]]
    yy = [float(v) for v in r["y"][1:-1]]
    faces = set(sec.faces())
    m0, n0 = float(r["M"][0]), float(r["N"][0])
    lead = 1e3 * (max(xs) - min(xs) + 1.0)
    legs = [(-1, zz[0] - lead * n0, yy[0] - lead * m0, 0)] + [(a, zz[a], yy[a], a + 1) for a in range(len(zz) - 1)]
    for a, za, ya, b in legs:
        zb, yb = zz[b], yy[b]
        for k in faces - {a, b}:
            if (za - xs[k]) * (zb - xs[k]) < 0.0:
                y = abs(ya + (xs[k] - za) / (zb - za) * (yb - ya))
                if sec.hole(k) <= y <= sec.semi_diameters[k]:
                    return True
    return any(abs(yy[m - 1]) < sec.hole(m - 1) for m in sec.mirrors)


def section_of(optic: Any, *, wavelength_um: Optional[float] = None, position=(0.0, 0.0)) -> LensSection:
    """The lens's meridional section, its indices at ``wavelength_um`` (the primary by default), each glass's rim
    lowered where its faces would cross below it (`LensSection.fitted`; `clipped_elements` names them). A group
    moved in the lens (`group_offsets`) is moved alike in the section, its rims and the stop the lens's on the axis.

    Raises:
        ValueError: A surface that is not a sphere, a plane, a conic or an even asphere, a mirror the section cannot
            lay out, or a surface no ray of the lens reaches.
    """
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    offsets = group_offsets(optic)
    sec = _as_drawn(_on_axis(optic), w, position).fitted()[0]
    return sec.moved(offsets) if any(o != (0.0, 0.0) for o in offsets) else sec


def clipped_elements(optic: Any, *, wavelength_um: Optional[float] = None) -> List[str]:
    """The elements (``E1``, ``E2``, ... as the section names them) whose faces cross below the height the
    lens's rays reach there: the 2D glass is cut lower, and those rays meet its rim."""
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    return [f"E{e}" for e in _as_drawn(_on_axis(optic), w).fitted()[1]]


def field_pupils(optic: Any, fields: Sequence[float] = (0.0, 0.7, 1.0), *,
                 wavelength_um: Optional[float] = None) -> List[Dict[str, float]]:
    """Each field's beam as the lens takes it in: its angle in degrees (the real chief ray's, in the section's
    sign, rising positive) and its pupil, the heights from the axis at which its real marginal rays (pupil -1 and
    +1, the field's vignetting applied) cross the first vertex's plane; and its ``depth``, the distance across the
    plane between its real sagittal marginal rays (pupil x -1 and +1) there, the width out of the plane a 3D beam
    takes (off the axis the pupil is wider there than across it in the plane, by about 1/cos of the angle; a
    field vignetted tangentially is narrower in the plane only): ``{"field", "angle_deg", "low", "high",
    "depth"}``.

    Raises:
        ValueError: A field whose chief or marginal ray does not reach the image.
    """
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    z1 = nominal_vertices(optic)[1]
    out = []
    for Hy in fields:
        at = []
        for Py in (0.0, -1.0, 1.0):
            r = _trace(optic, float(Hy), Py, w)
            if not np.all(np.isfinite(r["y"][1:])):
                raise ValueError(f"field {Hy:g}: the ray at pupil {Py:g} does not reach the image")
            m, n = float(r["M"][0]), float(r["N"][0])
            at.append((float(r["y"][1]) - (float(r["z"][1]) - z1) * m / n, math.degrees(math.atan2(m, n))))
        side = []
        for Px in (-1.0, 1.0):
            r = _trace(optic, float(Hy), 0.0, w, Px=Px)
            if not np.all(np.isfinite(r["x"][1:])):
                raise ValueError(f"field {Hy:g}: the sagittal ray at pupil x {Px:g} does not reach the image")
            side.append(float(r["x"][1]) - (float(r["z"][1]) - z1) * float(r["L"][0]) / float(r["N"][0]))
        out.append({"field": float(Hy), "angle_deg": at[0][1], "low": min(at[1][0], at[2][0]),
                    "high": max(at[1][0], at[2][0]), "depth": abs(side[1] - side[0])})
    return out


def lit_section(optic: Any, fields: Sequence[float] = (0.0, 0.7, 1.0), *, ray_density: float = 0.5,
                axis: Any = None, wavelength_um: Optional[float] = None) -> Any:
    """The lens's section in a scene, lit by a beam at each field (shares of the largest) that is the lens's own:
    at its real chief ray's angle, between its real marginal rays, as deep out of the plane as its sagittal
    marginal rays are apart (`field_pupils`): in 3D an ellipse, so the stop, the glasses' rims and the lens's
    vignetting pass what they pass in the sequential trace. Along ``axis`` (`LensSection.frame`).
    """
    sec = section_of(optic, wavelength_um=wavelength_um)
    beams = field_pupils(optic, fields, wavelength_um=wavelength_um)
    return sec.lit_scene([b["angle_deg"] for b in beams], 0.0, ray_density=ray_density, axis=axis,
                         pupils=[(b["low"], b["high"]) for b in beams], depths=[b["depth"] for b in beams])


def compare_section(optic: Any, *, fields: Sequence[float] = (0.0, 0.7, 1.0), pupil: Sequence[float] = PUPIL,
                    wavelength_um: Optional[float] = None, lead_mm: float = 10.0) -> Dict[str, Any]:
    """The same meridional rays traced by Optiland and in the 2D section: their heights on the image plane.

    Args:
        fields: Normalised field heights (1 is the lens's largest field).
        pupil: Normalised pupil heights; the fields' vignetting is applied by Optiland, and the 2D ray starts on
            Optiland's.
        wavelength_um: The wavelength; the primary by default.
        lead_mm: How far before the first surface each 2D ray starts, along its direction.

    Returns:
        ``{"wavelength_um", "tolerance_mm", "flattened", "clipped", "rays", "worst_mm", "agree", "both_stopped",
        "one_stopped", "obscured", "table"}``: ``clipped`` the elements cut below their rays (`clipped_elements`);
        ``obscured`` the rays the section's mirrors or glasses stand in the way of (`obscured`; not compared, and
        one the 2D scene lets through counts as ``one_stopped``);
        ``table`` one row per ray (``Hy``, ``Py``, ``optiland_mm``, ``section_mm``, ``difference_mm``); ``agree``
        whether every ray that reached the image in both is within `TOLERANCE_MM` and none reached it in one only.
    """
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    sec = section_of(optic, wavelength_um=w)
    z1 = nominal_vertices(optic)[1]
    table: List[Dict[str, Any]] = []
    both = one = hidden = 0
    for Hy in fields:
        for Py in pupil:
            r = _trace(optic, Hy, Py, w)
            y_o = float(r["y"][-1])
            n0, m0 = float(r["N"][0]), float(r["M"][0])
            start = (float(r["z"][1]) - z1 - lead_mm * n0, float(r["y"][1]) - lead_mm * m0)
            got = sec.trace(start, (n0, m0))
            y_s = got.height
            ok_o, ok_s = math.isfinite(y_o), math.isfinite(y_s)
            if ok_o and sec.mirrors and obscured(sec, r, z1):
                hidden += 1
                table.append({"Hy": float(Hy), "Py": float(Py), "optiland_mm": y_o,
                              "section_mm": y_s if ok_s else None, "difference_mm": None, "obscured": True})
                if ok_s:                                   # the 2D scene let through a ray it should stop
                    one += 1
                continue
            if not ok_o and not ok_s:
                both += 1
            elif ok_o != ok_s:
                one += 1
            table.append({"Hy": float(Hy), "Py": float(Py), "optiland_mm": y_o if ok_o else None,
                          "section_mm": y_s if ok_s else None,
                          "difference_mm": abs(y_s - y_o) if ok_o and ok_s else None, "obscured": False})
    diffs = [t["difference_mm"] for t in table if t["difference_mm"] is not None]
    worst = max(diffs) if diffs else None
    return {"wavelength_um": w, "tolerance_mm": TOLERANCE_MM, "flattened": sec.flattened,
            "clipped": clipped_elements(optic, wavelength_um=w), "rays": len(table),
            "worst_mm": worst,
            "agree": bool(diffs) and worst <= TOLERANCE_MM and one == 0, "both_stopped": both, "one_stopped": one,
            "obscured": hidden, "table": table}


def traced_section(optic: Any, field_hy: Sequence[float] = (0.0, 0.7, 1.0), *, ray_density: float = 1.0,
                   overfill: float = 1.0, barrel: bool = True, wavelength_um: Optional[float] = None,
                   context_name: Optional[str] = None, axis: Any = None, max_rays: int = 200000,
                   min_brightness_exp: int = 4) -> Dict[str, Any]:
    """The lens's lit section run by the 2D simulator into an agent context of its own, with its faces mapped to
    the lens's surfaces.

    Args:
        field_hy: Normalised field heights, shares of the largest field, one beam each (`field_pupils`).
        ray_density: Rays per mm of each beam, about.
        overfill: Each beam's width over the lens's own pupil at its field (1: the pupil; 1.3: 30 % wider,
            about its centre), so the rims and the stop have light to stop.
        barrel: Put the lens in a barrel (`LensSection.add_barrel`), which stops the light that passes beside the
            glasses or leaves them steeply after a reflection, as a mount does; without it that light reaches
            the image as no lens lets it.
        wavelength_um: The indices' wavelength; the primary by default.
        context_name: The agent context the run goes into (the core's `set_context_from_result`); by default
            the lens's name with " (2D)", or "lens (2D)". The active context is left as it was.
        max_rays: The simulator's limit on segments.
        min_brightness_exp: A ray dimmer than 10^-exp of a source ray is not traced (the scene's
            ``min_brightness_exp``). The default, 4, keeps the ghosts of two reflections (a few 10^-3) and drops
            those of four; the scene's own default, 2, would drop most ghosts.

    Returns:
        ``{"context", "segments", "image_rays", "tables", "wavelength_um", "field_hy", "overfill", "barrel",
        "semi_diameters", "faces"}``: ``tables`` the row counts of `surface_map`, `surface_hits` and `image_paths`;
        ``semi_diameters`` "record" when the lens's clear semi-diameters are the rims, "rays" when the section
        sized them from the lens's rays.

    Raises:
        ValueError: An ``overfill`` that is not positive, or what `section_of` and `field_pupils` refuse.
    """
    from ray_tracing_shapely.analysis.agentic_db import populate_surface_tables  # noqa: PLC0415
    from ray_tracing_shapely.analysis.agentic_tools import get_context, set_context_from_result  # noqa: PLC0415
    from ray_tracing_shapely.core.simulator import Simulator  # noqa: PLC0415

    from .lens_prescription import prescription_of  # noqa: PLC0415
    if not overfill > 0.0:
        raise ValueError(f"the overfill is a positive factor, got {overfill:g}")
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    sec = section_of(optic, wavelength_um=w)
    rims = "rays"
    try:
        record = prescription_of(optic)
        clear = [s.semi_diameter for s in record.surfaces]
        if record.surfaces and all(c is not None for c in clear) and len(clear) == len(sec.radii):
            sec = replace(sec, semi_diameters=tuple(float(c) for c in clear), per_face=True)
            rims = "record"
        name = record.name or "lens"
    except ValueError:                                     # a lens the record cannot hold keeps the drawn rims
        name = "lens"
    beams = field_pupils(optic, field_hy, wavelength_um=w)
    pupils = []
    for b in beams:
        c, h = 0.5 * (b["low"] + b["high"]), 0.5 * (b["high"] - b["low"]) * float(overfill)
        pupils.append((c - h, c + h))
    scene = sec.lit_scene([b["angle_deg"] for b in beams], 0.0, ray_density=ray_density, axis=axis, pupils=pupils,
                          depths=[b["depth"] for b in beams])
    scene.min_brightness_exp = int(min_brightness_exp)
    if barrel:
        sec.add_barrel(scene, axis=axis)
    result = Simulator(scene, max_rays=max_rays, record_surface_hits=True).run_with_result(name=name)
    ctx_name = context_name or f"{name} (2D)"
    set_context_from_result(scene, result, context_name=ctx_name, origin="lens section")
    ctx = get_context(ctx_name)
    faces = sec.face_map()
    counts = populate_surface_tables(ctx["db"], scene, result.segments, faces, detector_hits=ctx["detector_hits"])
    return {"context": ctx_name, "segments": len(result.segments), "image_rays": counts["image_paths"],
            "tables": counts, "wavelength_um": w, "field_hy": [float(f) for f in field_hy], "overfill": float(overfill),
            "barrel": bool(barrel), "semi_diameters": rims, "faces": faces}


__all__ = ["GLASS_MARGIN", "HOLE_MARGIN", "PUPIL", "RIGID_TOL", "STOP_MARGIN", "TOLERANCE_MM", "clipped_elements", "compare_section",
           "field_pupils", "glass_groups", "group_offsets", "lit_section", "moved_optic", "nominal_vertices", "obscured",
           "section_of", "traced_section"]
