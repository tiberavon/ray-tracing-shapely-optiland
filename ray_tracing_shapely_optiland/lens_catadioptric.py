"""
Python-specific module: lens_catadioptric -- a catadioptric lens's physical faces, each used once or several times by the sequential model: read off an Optiland Optic or built from one record each, with their extents, the obscuration by real rays, and a drawing that shows each face once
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
Catadioptric lenses: one record per physical face
===============================================================================
A sequential model lists a surface at each pass of the light. A Mangin
mirror's front face is met twice, once going in and once coming back; a
Cassegrain whose secondary is silvered on a lens's face meets that face once
as glass and once as a mirror. A design program holds the repeated rows equal
by "pickups". This module keeps one record per physical face:

- `faces_of(optic)`: the physical faces of an Optiland ``Optic``, in order of
  first use, each with the sequential surfaces that use it (its passes) and
  those that reflect. Surfaces at one vertex with one shape are one face (a
  zero-thickness split of a glass is one face too). Two surfaces at one vertex
  whose radii differ by less than `PICKUP_DRIFT` but more than the tolerance
  are refused: a pickup that has drifted.
- `catadioptric_optic(faces, path, ...)`: an ``Optic`` built from one record
  per face and the path of the light through them, so every pass of a face is
  the same shape by construction.
- `face_extents(optic)`: each face's rim (the highest real ray at any pass),
  its silvered zone (the highest ray at a reflecting pass), and its hole: the
  highest a ray stands where, on a later leg, it crosses the face or passes
  through a glass the face bounds.
- `blocked_rays(optic)` and `obscured_share(optic)`: which rays, and the share of a uniform grid over the entrance pupil
  whose rays are blocked on the way: a leg that crosses a face, or passes
  through a glass, that it is not going to or coming from, between that face's
  hole and rim, or a transmitting pass that meets a face's silvered zone (the
  silvered spot that is a secondary mirror is opaque to the light going in).
  This is the obscuration a sequential trace does not have.
- `draw_faces(optic)` and `draw_faces_3d(optic)`: the lens with each face
  drawn once, from its hole to its rim, silvered zones dark, glass shaded,
  and the real rays from Optiland's recorded points, each ray ending where it
  is blocked. The 3D drawing revolves each face over three quarters of a turn.

Lengths in mm, along Optiland's axis with the first surface's vertex at 0.
Faces are spheres, planes, conics and even aspheres (Optiland's
``StandardGeometry``, ``Plane`` and ``EvenAsphere``), on the axis.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.lenses.singlet import face_sag

from .lens_section import _face, _is_mirror, nominal_vertices

#: Surfaces at one vertex whose radii differ by less than this share, but by more than the tolerance, are a
#: drifted pickup.
PICKUP_DRIFT = 1e-3
#: A hole is this much wider than the rays that pass through it.
HOLE_MARGIN = 1.02
#: Points sampled along each leg to find where it passes through a glass.
LEG_SAMPLES = 24
#: A leg shorter than this share of the system's length (an image on a last face) is not searched.
SHORT_LEG = 1e-4


class PickupError(ValueError):
    """Two passes of one face that are not the same shape."""


@dataclass(frozen=True)
class Face:
    """One physical face.

    Attributes:
        name: ``F1``, ``F2``, ... in order of first use.
        vertex: The vertex's axial position.
        radius, conic, aspherics: The shape (Optiland's sign; aspherics from r²).
        passes: The sequential surfaces (Optiland's index, from 1) that use the face.
        reflects: Those passes that are mirrors.
    """

    name: str
    vertex: float
    radius: float
    conic: float
    aspherics: Tuple[float, ...]
    passes: Tuple[int, ...]
    reflects: Tuple[int, ...]

    def sag(self, h: float) -> float:
        return face_sag(abs(h), self.radius, self.conic, self.aspherics)

    def z(self, h: float) -> float:
        """The face's axial position at height ``h``."""
        return self.vertex + self.sag(h)


def _same_shape(a: Tuple[float, float, Tuple[float, ...]], b: Tuple[float, float, Tuple[float, ...]],
                tol: float) -> bool:
    (ra, ka, aa), (rb, kb, ab) = a, b
    ca = 0.0 if math.isinf(ra) else 1.0 / ra
    cb = 0.0 if math.isinf(rb) else 1.0 / rb
    n = max(len(aa), len(ab))
    aa, ab = aa + (0.0,) * (n - len(aa)), ab + (0.0,) * (n - len(ab))
    return (abs(ca - cb) <= tol * max(abs(ca), abs(cb), 1e-12) and abs(ka - kb) <= tol
            and all(abs(x - y) <= tol * max(abs(x), abs(y), 1e-30) for x, y in zip(aa, ab)))


def faces_of(optic: Any, *, tol: float = 1e-9) -> List[Face]:
    """The physical faces of a sequential lens, each with its passes.

    Raises:
        PickupError: two surfaces at one vertex whose shapes nearly agree but not within ``tol``.
        ValueError: a surface that is not a sphere, a plane, a conic or an even asphere.
    """
    s = optic.surfaces
    z = nominal_vertices(optic)
    scale = max(abs(v) for v in z[1:-1]) or 1.0
    groups: List[Dict[str, Any]] = []
    for k in range(1, s.num_surfaces - 1):
        shape = _face(s[k], k)
        for g in groups:
            if abs(g["vertex"] - z[k]) > tol * scale:
                continue
            if _same_shape(g["shape"], shape, tol):
                g["passes"].append(k)
                if _is_mirror(s[k]):
                    g["reflects"].append(k)
                break
            ra, rb = g["shape"][0], shape[0]
            if math.isfinite(ra) and math.isfinite(rb) and abs(ra - rb) <= PICKUP_DRIFT * abs(ra):
                raise PickupError(f"surfaces {g['passes'][0]} and {k} stand at one vertex with radii {ra!r} and "
                                  f"{rb!r}: one face whose passes have drifted apart")
        else:
            groups.append({"vertex": z[k], "shape": shape, "passes": [k], "reflects": [k] if _is_mirror(s[k]) else []})
    return [Face(f"F{i + 1}", g["vertex"], g["shape"][0], g["shape"][1], g["shape"][2], tuple(g["passes"]),
                 tuple(g["reflects"])) for i, g in enumerate(groups)]


def face_of_surface(faces: Sequence[Face]) -> Dict[int, Face]:
    """Each sequential surface's face."""
    return {k: f for f in faces for k in f.passes}


def catadioptric_optic(faces: Mapping[str, Tuple[Any, ...]], path: Sequence[Tuple[str, Any, float]], *,
                       stop: int = 1, epd: float, field_deg: Sequence[float] = (0.0,),
                       wavelengths_um: Sequence[float] = (0.5876,), primary_um: Optional[float] = None) -> Any:
    """An Optiland ``Optic`` built from one record per face.

    Args:
        faces: Each face's record by name: ``(radius,)``, ``(radius, conic)`` or ``(radius, conic, aspherics)``,
            Optiland's sign, aspherics from r².
        path: The light's path in order: ``(face, medium, thickness)`` per pass; ``medium`` is what follows the
            pass (``"air"``, an Optiland material, or ``"mirror"``: the face reflects, the medium before it
            continues), ``thickness`` the signed distance to the next pass (the last: to the image).
        stop: The pass that is the stop, counted from 1.
        epd, field_deg, wavelengths_um, primary_um: The object at infinity, as Optiland takes them.

    Raises:
        KeyError: a pass naming a face with no record.
        ValueError: an empty path, or the stop outside it.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    if not path:
        raise ValueError("a path of at least one pass")
    if not 1 <= stop <= len(path):
        raise ValueError(f"the stop is pass {stop}, outside 1..{len(path)}")
    o = Optic()
    o.surfaces.add(index=0, radius=math.inf, thickness=math.inf)
    for i, (name, medium, thickness) in enumerate(path, start=1):
        rec = tuple(faces[name])
        radius = float(rec[0])
        conic = float(rec[1]) if len(rec) > 1 else 0.0
        asph = tuple(float(a) for a in rec[2]) if len(rec) > 2 else ()
        kw: Dict[str, Any] = {"index": i, "radius": radius, "thickness": float(thickness), "material": medium,
                              "conic": conic, "is_stop": i == stop}
        if any(asph):
            kw.update(surface_type="even_asphere", coefficients=list(asph))
        o.surfaces.add(**kw)
    o.surfaces.add(index=len(path) + 1)
    o.set_aperture(aperture_type="EPD", value=float(epd))
    o.fields.set_type(field_type="angle")
    for a in field_deg:
        o.fields.add(y=float(a))
    waves = [float(w) for w in wavelengths_um]
    first = waves[0] if primary_um is None else float(primary_um)
    for w in waves:
        o.wavelengths.add(value=w, is_primary=abs(w - first) < 1e-12)
    return o


# --- the rays ----------------------------------------------------------------------------------------------

def _paths(optic: Any, Hx: np.ndarray, Hy: np.ndarray, Px: np.ndarray, Py: np.ndarray,
           wavelength_um: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each ray's recorded points (x, y, z: surfaces × rays) and its direction before surface 1."""
    optic.trace_generic(Hx, Hy, Px, Py, float(wavelength_um))
    s = optic.surfaces
    def grid(a: Any) -> np.ndarray:
        import optiland.backend as be  # noqa: PLC0415
        return np.atleast_2d(np.asarray(be.to_numpy(a), dtype=float)).reshape(s.num_surfaces, -1)
    return grid(s.x), grid(s.y), grid(s.z), np.vstack([grid(s.L)[0], grid(s.M)[0], grid(s.N)[0]])


def _bodies(optic: Any, faces: Sequence[Face]) -> Dict[Tuple[str, str], List[int]]:
    """The glasses: each pair of faces with glass between two consecutive passes, and the passes (the first
    surface of each traverse) that run through it."""
    import optiland.backend as be  # noqa: PLC0415
    of = face_of_surface(faces)
    w = float(optic.primary_wavelength)
    out: Dict[Tuple[str, str], List[int]] = {}
    s = optic.surfaces
    for k in range(1, s.num_surfaces - 2):
        n = float(np.ravel(be.to_numpy(s[k].material_post.n(w)))[0])
        if abs(n - 1.0) < 1e-9:
            continue
        a, b = of[k], of[k + 1]
        if a.name == b.name:
            continue                                          # a zero-thickness split
        key = tuple(sorted((a.name, b.name), key=lambda nm: int(nm[1:])))
        out.setdefault(key, []).append(k)
    return out


def _leg_points(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    t = np.linspace(0.0, 1.0, LEG_SAMPLES + 2)[1:-1, None]
    return p0[None, :] + t * (p1 - p0)[None, :]


def _between(fa: Face, fb: Face, h: float, z: float) -> bool:
    za, zb = fa.z(h), fb.z(h)
    if not (math.isfinite(za) and math.isfinite(zb)):
        return False
    return min(za, zb) < z < max(za, zb)


def _crosses(face: Face, p0: np.ndarray, p1: np.ndarray) -> Optional[float]:
    """Where the segment p0-p1 crosses the face, as a height; None if it does not."""
    def side(p: np.ndarray) -> float:
        zf = face.z(math.hypot(p[0], p[1]))
        return p[2] - zf if math.isfinite(zf) else math.nan
    a, b = side(p0), side(p1)
    if not (math.isfinite(a) and math.isfinite(b)) or a * b >= 0.0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        m = side(p0 + mid * (p1 - p0))
        if not math.isfinite(m):
            return None
        if (m < 0.0) == (a < 0.0):
            lo = mid
        else:
            hi = mid
    p = p0 + lo * (p1 - p0)
    return math.hypot(p[0], p[1])


def _length(faces: Sequence[Face]) -> float:
    zs = [f.vertex for f in faces]
    return max(zs) - min(zs) if len(zs) > 1 else 1.0


def _grid(n: int) -> Tuple[np.ndarray, np.ndarray]:
    u = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(u, u)
    keep = X ** 2 + Y ** 2 <= 1.0
    return X[keep], Y[keep]


@dataclass(frozen=True)
class Extent:
    """A face's extent: ``rim`` the highest ray at any pass, ``silvered`` the highest at a reflecting pass (0 for
    none), ``hole`` the highest ray that a later leg sends through it (0 for none), all times their margins."""

    rim: float
    silvered: float
    hole: float


def face_extents(optic: Any, faces: Optional[Sequence[Face]] = None, *, fields: Sequence[float] = (0.0, 0.5, 1.0),
                 pupil: int = 11, margin: float = 1.01) -> Dict[str, Extent]:
    """Each face's rim, silvered zone and hole from the lens's real rays at ``fields`` (normalised) over a
    ``pupil`` × ``pupil`` grid on the entrance pupil, at the primary wavelength."""
    faces = faces_of(optic) if faces is None else list(faces)
    of = face_of_surface(faces)
    bodies = _bodies(optic, faces)
    by_name = {f.name: f for f in faces}
    Px, Py = _grid(pupil)
    rim = {f.name: 0.0 for f in faces}
    silv = {f.name: 0.0 for f in faces}
    hole = {f.name: 0.0 for f in faces}
    n = optic.surfaces.num_surfaces
    short = SHORT_LEG * _length(faces)
    for Hy in fields:
        x, y, z, _ = _paths(optic, np.zeros_like(Px), np.full_like(Px, float(Hy)), Px, Py, optic.primary_wavelength)
        ok = np.all(np.isfinite(y[1:]), axis=0)
        for k in range(1, n - 1):
            h = np.hypot(x[k], y[k])[ok]
            if h.size:
                f = of[k]
                rim[f.name] = max(rim[f.name], float(h.max()))
                if k in f.reflects:
                    silv[f.name] = max(silv[f.name], float(h.max()))
        for j in np.nonzero(ok)[0]:
            P = np.stack([x[:, j], y[:, j], z[:, j]], axis=1)
            for a in range(1, n - 1):
                p0, p1 = P[a], P[a + 1]
                if np.linalg.norm(p1 - p0) < short:
                    continue
                for f in faces:
                    if a < max(f.passes) or a in f.passes or (a + 1) in f.passes:
                        continue                              # only legs after the face's last pass
                    c = _crosses(f, p0, p1)
                    if c is not None:
                        hole[f.name] = max(hole[f.name], c)
                for (na, nb), runs in bodies.items():
                    fa, fb = by_name[na], by_name[nb]
                    if a in runs or a < max(max(fa.passes), max(fb.passes)):
                        continue
                    for q in _leg_points(p0, p1):
                        hq = math.hypot(q[0], q[1])
                        if _between(fa, fb, hq, q[2]):
                            hole[na] = max(hole[na], hq)
                            hole[nb] = max(hole[nb], hq)
    return {k: Extent(rim[k] * margin, silv[k] * margin, hole[k] * HOLE_MARGIN) for k in rim}


def _blocked_at(P: np.ndarray, lead: np.ndarray, faces: Sequence[Face], ext: Mapping[str, Extent],
                bodies: Mapping[Tuple[str, str], List[int]], of: Mapping[int, Face]) -> Optional[int]:
    """The leg (0: the one arriving at surface 1) on which a ray is blocked, or None."""
    by_name = {f.name: f for f in faces}
    for k in range(1, len(P) - 1):                            # a silvered zone met on a transmitting pass
        f = of.get(k)
        split = (k - 1) in f.reflects or (k + 1) in f.reflects if f is not None else False
        if f is not None and k not in f.reflects and not split and ext[f.name].silvered > 0.0:
            if ext[f.name].hole <= math.hypot(P[k][0], P[k][1]) <= ext[f.name].silvered:
                return k - 1
    legs = [(0, lead, P[1])] + [(a, P[a], P[a + 1]) for a in range(1, len(P) - 1)]
    short = SHORT_LEG * _length(faces)
    for a, p0, p1 in legs:
        if np.linalg.norm(p1 - p0) < short:
            continue
        ends = {of[k].name for k in (a, a + 1) if k in of}
        for f in faces:
            if f.name in ends:
                continue
            c = _crosses(f, p0, p1)
            e = ext[f.name]
            if c is not None and e.hole <= c <= e.rim and (f.reflects or any(f.name in key for key in bodies)):
                return a
        for (na, nb), runs in bodies.items():
            if a in runs:
                continue
            fa, fb = by_name[na], by_name[nb]
            lo = max(ext[na].hole, ext[nb].hole)
            hi = min(ext[na].rim, ext[nb].rim)
            for q in _leg_points(p0, p1):
                hq = math.hypot(q[0], q[1])
                if lo <= hq <= hi and _between(fa, fb, hq, q[2]):
                    return a
    return None


def blocked_rays(optic: Any, *, field: float = 0.0, pupil: int = 41, wavelength_um: Optional[float] = None,
                 extents: Optional[Mapping[str, Extent]] = None) -> Dict[str, np.ndarray]:
    """Which rays of a uniform ``pupil`` × ``pupil`` grid over the entrance pupil are blocked, at the normalised
    ``field`` and ``wavelength_um`` (default the primary); the extents are the primary wavelength's.

    Returns:
        ``Px``, ``Py`` (normalised pupil coordinates of the grid's rays inside the pupil) and ``blocked``
        (booleans; a ray Optiland cannot trace counts as blocked).
    """
    faces = faces_of(optic)
    ext = face_extents(optic, faces) if extents is None else extents
    of = face_of_surface(faces)
    bodies = _bodies(optic, faces)
    Px, Py = _grid(pupil)
    w = optic.primary_wavelength if wavelength_um is None else float(wavelength_um)
    x, y, z, d = _paths(optic, np.zeros_like(Px), np.full_like(Px, float(field)), Px, Py, w)
    span = max(abs(f.vertex) for f in faces) + max(e.rim for e in ext.values()) + 1.0
    blocked = np.zeros(Px.size, dtype=bool)
    for j in range(Px.size):
        P = np.stack([x[:, j], y[:, j], z[:, j]], axis=1)
        if not np.all(np.isfinite(P[1:])):
            blocked[j] = True
            continue
        lead = P[1] - 10.0 * span * d[:, j] / np.linalg.norm(d[:, j])
        blocked[j] = _blocked_at(P, lead, faces, ext, bodies, of) is not None
    return {"Px": Px, "Py": Py, "blocked": blocked}


def obscured_share(optic: Any, *, field: float = 0.0, pupil: int = 41,
                   extents: Optional[Mapping[str, Extent]] = None) -> Dict[str, float]:
    """The share of a uniform ``pupil`` × ``pupil`` grid over the entrance pupil whose rays are blocked, at the
    normalised ``field``, the primary wavelength.

    Returns:
        ``share`` (blocked over all), ``rays`` (the grid's count), ``linear`` (the square root of the share: the
        linear obstruction a central disc of that area would have).
    """
    b = blocked_rays(optic, field=field, pupil=pupil, extents=extents)["blocked"]
    share = float(b.mean())
    return {"share": share, "rays": float(b.size), "linear": math.sqrt(share)}


# --- the drawings --------------------------------------------------------------------------------------------

def _curve(f: Face, lo: float, hi: float, n: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    h = np.linspace(lo, hi, n)
    return np.array([f.z(v) for v in h]), h


def draw_faces(optic: Any, *, ax: Any = None, fields: Sequence[float] = (0.0, 1.0), rays: int = 7,
               extents: Optional[Mapping[str, Extent]] = None, title: str = "") -> Tuple[Any, Any, Dict[str, int]]:
    """The lens's meridional section with each face drawn once, and its real rays.

    Returns:
        The figure, the axes, and a count: ``faces`` drawn (each once), ``surfaces`` in the sequential model,
        ``rays`` drawn and ``blocked`` among them.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415
    faces = faces_of(optic)
    ext = face_extents(optic, faces) if extents is None else extents
    of = face_of_surface(faces)
    bodies = _bodies(optic, faces)
    by_name = {f.name: f for f in faces}
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 3.4))
    else:
        fig = ax.figure
    for (na, nb) in bodies:
        fa, fb = by_name[na], by_name[nb]
        lo, hi = max(ext[na].hole, ext[nb].hole), min(ext[na].rim, ext[nb].rim)
        if hi <= lo:
            continue
        for sgn in (1.0, -1.0):
            za, h = _curve(fa, lo, hi)
            zb, _ = _curve(fb, lo, hi)
            ax.fill(np.concatenate([za, zb[::-1]]), sgn * np.concatenate([h, h[::-1]]), color="0.85", lw=0)
    for f in faces:
        e = ext[f.name]
        for sgn in (1.0, -1.0):
            zc, h = _curve(f, e.hole, e.rim)
            ax.plot(zc, sgn * h, color="0.25", lw=0.9)
            if e.silvered > e.hole:
                zs, hs = _curve(f, e.hole, min(e.silvered, e.rim))
                ax.plot(zs, sgn * hs, color="k", lw=2.4)
    colours = ("C0", "C1", "C2", "C3", "C4")
    drawn = blocked = 0
    for i, Hy in enumerate(fields):
        Py = np.linspace(-1.0, 1.0, rays)
        x, y, z, d = _paths(optic, np.zeros_like(Py), np.full_like(Py, float(Hy)), np.zeros_like(Py), Py,
                            optic.primary_wavelength)
        span = max(abs(f.vertex) for f in faces) * 0.15 + max(e.rim for e in ext.values())
        for j in range(Py.size):
            P = np.stack([x[:, j], y[:, j], z[:, j]], axis=1)
            if not np.all(np.isfinite(P[1:])):
                continue
            lead = P[1] - span * d[:, j] / np.linalg.norm(d[:, j])
            at = _blocked_at(P, lead, faces, ext, bodies, of)
            pts = np.vstack([lead[None, :], P[1:]])
            if at is not None:
                pts = pts[: at + 2]
                blocked += 1
            ax.plot(pts[:, 2], pts[:, 1], color=colours[i % len(colours)], lw=0.6, alpha=0.4 if at is not None else 0.9)
            drawn += 1
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("z, mm")
    ax.set_ylabel("y, mm")
    ax.set_title(title or "each face drawn once")
    return fig, ax, {"faces": len(faces), "surfaces": optic.surfaces.num_surfaces - 2, "rays": drawn,
                     "blocked": blocked}


def draw_faces_3d(optic: Any, *, extents: Optional[Mapping[str, Extent]] = None, rays: int = 9,
                  field: float = 0.0, title: str = "", elev: float = 18.0, azim: float = -60.0) -> Tuple[Any, Any]:
    """Each face revolved once over three quarters of a turn (silvered zones dark), and a fan of real rays in the
    meridional and sagittal planes, each ending where it is blocked."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    faces = faces_of(optic)
    ext = face_extents(optic, faces) if extents is None else extents
    of = face_of_surface(faces)
    bodies = _bodies(optic, faces)
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")
    phi = np.linspace(0.0, 1.5 * math.pi, 40)
    for f in faces:
        e = ext[f.name]
        for lo, hi, colour in ((e.hole, min(e.silvered, e.rim), "0.15"), (max(e.silvered, e.hole), e.rim, "0.7")):
            if hi <= lo:
                continue
            zc, h = _curve(f, lo, hi, 20)
            Z, PHI = np.meshgrid(zc, phi)
            H, _ = np.meshgrid(h, phi)
            ax.plot_surface(Z, H * np.cos(PHI), H * np.sin(PHI), color=colour, alpha=0.35, linewidth=0)
    u = np.linspace(-1.0, 1.0, rays)
    for Px, Py in ((np.zeros_like(u), u), (u, np.zeros_like(u))):
        x, y, z, d = _paths(optic, np.zeros_like(u), np.full_like(u, float(field)), Px, Py, optic.primary_wavelength)
        span = max(e.rim for e in ext.values())
        for j in range(u.size):
            P = np.stack([x[:, j], y[:, j], z[:, j]], axis=1)
            if not np.all(np.isfinite(P[1:])):
                continue
            lead = P[1] - span * d[:, j] / np.linalg.norm(d[:, j])
            at = _blocked_at(P, lead, faces, ext, bodies, of)
            pts = np.vstack([lead[None, :], P[1:]])
            if at is not None:
                pts = pts[: at + 2]
            ax.plot(pts[:, 2], pts[:, 0], pts[:, 1], color="C3" if at is not None else "C0", lw=0.6)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("z")
    ax.set_box_aspect((2.0, 1.0, 1.0))
    ax.set_title(title or "each face revolved once")
    return fig, ax


__all__ = ["Extent", "Face", "HOLE_MARGIN", "PICKUP_DRIFT", "PickupError", "blocked_rays", "catadioptric_optic", "draw_faces",
           "draw_faces_3d", "face_extents", "face_of_surface", "faces_of", "obscured_share"]
