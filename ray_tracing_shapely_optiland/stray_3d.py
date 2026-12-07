"""
Python-specific module: stray-light paths of a 3D trace, read from Optiland's event log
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
STRAY 3D -- a non-sequential trace's light on its detectors, path by path
===============================================================================
The 2D scan (``ray_tracing_shapely.analysis.stray.stray_scan``) reads each
ray's events from its lineage. Optiland's non-sequential trace, run with
``record_paths=True``, logs every ray's hits by face (``<solid>.<label>``,
``""`` for a detector: `events`), so the same paths can be read in 3D: the
faces a ray met before a detector, grouped, with the flux it brought there.

A designed element's design paths (``BasePrism.design_paths``, labels) name
the faces; in 3D they are ``<solid>.<label>``. A path that is one of them is
design light; otherwise its **order** is its faces outside the closest one
(length less the longest common subsequence), as in 2D.

**Kinds** (``faces=``, the solids' faces by name: `faces_of`). The log
names the face, not what happened there, but it gives each hit's point and
the direction the ray arrived with, so the next event gives the direction it
left with. The face itself, intersected again at that point, gives the
normal and which medium is on which side; the kind follows as in 2D:
``refract`` (the direction Snell's law gives), ``reflect`` (the mirror
direction, below the critical angle), ``tir`` (the mirror direction past
it), or ``scatter`` (neither: a BSDF's lobe). A design path then matches
by face and kind, so a TIR and a refraction through the same faces are told
apart. Without ``faces`` the kinds are unknown and the paths are faces
only.

**A rough face** (`harvey_face`): a `HarveyFinish` of the 2D scene given to
a solid's face as Optiland's ``HarveyShackBSDF``, its lobe centred on the
ray Fresnel's branch chose (``transmissive_fraction`` 1) and its
``scatter_fraction`` the transmitted TIS at normal incidence (eq. 3.28) over
the lobe's share within the hemisphere: Optiland tabulates the lobe to
β = 2 and drops what falls past β = 1, 13 % of it at l = 0.01, g = 2.

**Limits.** Optiland draws one Fresnel branch per hit (a ghost is a ray
that drew the reflection) unless asked to split. Only the recorded rays are
read (``record_paths`` may record a subset), and a child ray of a split
starts at its own first event. The paths' flux adds up to
``result.total_flux_detected`` when every ray is recorded (`closes`).
Optiland's ``scatter_fraction`` is one probability per face: the 2D finish's
angle-dependent TIS, and its larger reflected-branch TIS, are not held
[assumed: the transmitted TIS at normal incidence]; its ABg lobe is
Harvey's only at s = -2 (`C-MFG-13`); a reflected ray that scatters is
given the far medium's index (Optiland's D-4 note).
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .events import DETECTOR, split_rays

#: Kinds of event, as the 2D scan names them.
KINDS = ("refract", "reflect", "tir", "scatter")


@dataclass(frozen=True)
class Path3D:
    """The faces some rays met before a detector, and the flux they brought.

    Attributes:
        faces: ``<solid>.<label>`` in order.
        flux: The flux at the detector.
        share: That over the flux the sources emitted.
        rays: How many rays.
        order: Events outside the closest design path (0 for one).
        kind: ``"design"``, ``"direct"`` (order 0, not a design path) or ``"stray"``.
        kinds: What happened at each face (`KINDS`), or empty when the scan was not given the faces.
    """

    faces: Tuple[str, ...]
    flux: float
    share: float
    rays: int
    order: int
    kind: str
    kinds: Tuple[str, ...] = ()

    @property
    def events(self) -> Tuple[Tuple[str, Optional[str]], ...]:
        """(face, kind) per event, the kind None when unknown."""
        return tuple(zip(self.faces, self.kinds or (None,) * len(self.faces)))

    def describe(self) -> str:
        steps = [f if k is None else f"{f}:{k}" for f, k in self.events]
        return f"{self.kind:6s} order {self.order}  {self.share:9.3e}  {' → '.join(steps) or '(direct)'}"

    def as_dict(self) -> Dict[str, Any]:
        return {"faces": list(self.faces), "kinds": list(self.kinds), "flux": self.flux, "share": self.share,
                "rays": self.rays, "order": self.order, "kind": self.kind}


@dataclass(frozen=True)
class StrayScan3D:
    """A 3D trace's light on its detectors, path by path."""

    emitted: float
    detected: Optional[float]
    design: Tuple[Tuple[Any, ...], ...]
    paths: Tuple[Path3D, ...]

    @property
    def total(self) -> float:
        return float(sum(p.flux for p in self.paths))

    def flux_of(self, kind: str) -> float:
        return float(sum(p.flux for p in self.paths if p.kind == kind))

    def stray(self) -> List[Path3D]:
        return [p for p in self.paths if p.kind == "stray"]

    def through(self, face: str, kind: Optional[str] = None) -> float:
        """The flux of the paths through a face (``<solid>.<label>``), or through it by one kind of event."""
        return float(sum(p.flux for p in self.paths
                         if any(f == face and (kind is None or k == kind) for f, k in p.events)))

    @property
    def closes(self) -> Optional[bool]:
        """The paths add up to the trace's detected flux (None if it was not given)."""
        if self.detected is None:
            return None
        return abs(self.total - self.detected) <= 1e-9 * max(abs(self.detected), self.emitted, 1e-300)

    def describe(self, top: int = 10) -> str:
        e = self.emitted or 1.0
        lines = [f"on the detectors: {self.total / e:.4f} of the emitted flux; design {self.flux_of('design') / e:.4f}, "
                 f"direct {self.flux_of('direct') / e:.2e}, stray {self.flux_of('stray') / e:.2e}"
                 + ("" if self.closes is None else ("; closes" if self.closes else "; DOES NOT CLOSE"))]
        lines += ["  " + p.describe() for p in self.paths[:top]]
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        return {"emitted": self.emitted, "detected": self.detected, "total": self.total, "closes": self.closes,
                "flux": {k: self.flux_of(k) for k in ("design", "direct", "stray")},
                "design": [list(d) for d in self.design], "paths": [p.as_dict() for p in self.paths]}


Step = Tuple[str, Optional[str]]


def _same(x: Step, y: Step) -> bool:
    return x[0] == y[0] and (x[1] is None or y[1] is None or x[1] == y[1])


def _lcs(a: Sequence[Step], b: Sequence[Step]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if _same(x, y) else max(row[j], row[j - 1])
            prev = cur
    return row[-1]


def _steps(path: Iterable[Any]) -> Tuple[Step, ...]:
    return tuple((str(e), None) if isinstance(e, str) else (str(e[0]), None if e[1] is None else str(e[1]))
                 for e in path)


def design_faces(solid: str, paths: Iterable[Iterable[Any]]) -> Tuple[Tuple[str, ...], ...]:
    """Design paths (``BasePrism.design_paths``: (label, kind) steps) as the 3D log's face names."""
    return tuple(tuple(f"{solid}.{step[0]}" for step in path) for path in paths)


def design_events(solid: str, paths: Iterable[Iterable[Any]]) -> Tuple[Tuple[Step, ...], ...]:
    """Design paths as (face name, kind) steps, to be matched by kind as well (a scan given ``faces``)."""
    return tuple(tuple((f"{solid}.{step[0]}", str(step[1])) for step in path) for path in paths)


def faces_of(*solids: Any) -> Dict[str, Any]:
    """The faces of the solids (each with ``surfaces``, as the bridge's solids), by their log names."""
    return {str(f.name): f for s in solids for f in s.surfaces}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)


def _kinds_at(face: Any, points: np.ndarray, d_in: np.ndarray, d_out: np.ndarray, wavelength: np.ndarray,
              tol: float) -> List[str]:
    """What happened at one face, for rays that met it at ``points`` arriving along ``d_in``."""
    from optiland.backend.utils import to_numpy  # noqa: PLC0415
    from optiland.nonsequential.ray_bundle import NSQRayBundle  # noqa: PLC0415

    n = len(points)
    back = 1e-3 * (1.0 + np.abs(points).max(axis=1))
    o = points - back[:, None] * d_in
    rays = NSQRayBundle(x=o[:, 0].copy(), y=o[:, 1].copy(), z=o[:, 2].copy(), L=d_in[:, 0].copy(),
                        M=d_in[:, 1].copy(), N=d_in[:, 2].copy(), flux=np.ones(n),
                        wavelength=np.asarray(wavelength, float), n_current=np.ones(n),
                        bounce=np.zeros(n, dtype=np.int32), alive=np.ones(n, dtype=bool),
                        ray_id=np.arange(n, dtype=np.int64))
    t, _, hit, n_geom = face.intersect(rays)
    hit = np.asarray(to_numpy(hit), bool) & (np.abs(np.asarray(to_numpy(t), float) - back) < 1e-3 * back + 1e-9)
    ng = _unit(np.asarray(to_numpy(n_geom), float))
    ci = (d_in * ng).sum(axis=1)
    forward = ci > 0                                        # crossing from material_front towards material_back
    m = np.where(forward[:, None], ng, -ng)                 # the normal along the crossing
    cos_i = np.abs(ci)
    nf = np.array([float(np.asarray(to_numpy(face.material_front.n(w))).ravel()[0]) for w in wavelength])
    nb = np.array([float(np.asarray(to_numpy(face.material_back.n(w))).ravel()[0]) for w in wavelength])
    eta = np.where(forward, nf / nb, nb / nf)
    k = 1.0 - eta ** 2 * (1.0 - cos_i ** 2)
    d_t = eta[:, None] * d_in + (np.sqrt(np.clip(k, 0.0, None)) - eta * cos_i)[:, None] * m
    d_r = d_in - 2.0 * cos_i[:, None] * m
    through = (d_out * m).sum(axis=1) > 0
    out = []
    for i in range(n):
        if not hit[i]:
            out.append("unknown")
        elif through[i]:
            out.append("refract" if k[i] >= 0 and np.linalg.norm(d_out[i] - d_t[i]) < tol else "scatter")
        elif np.linalg.norm(d_out[i] - d_r[i]) < tol:
            out.append("tir" if k[i] < 0 else "reflect")
        else:
            out.append("scatter")
    return out


def event_kinds(records: Sequence[Any], faces: Dict[str, Any], wavelengths: Dict[int, float], *,
                tol: float = 1e-6) -> Dict[int, Tuple[Optional[str], ...]]:
    """What happened at each face a ray met (`KINDS`; None at a face not in ``faces``), by ray id.

    Args:
        records: `events.RayRecord`s (``split_rays``).
        faces: The faces by log name (`faces_of`).
        wavelengths: Each ray's wavelength (µm), by ray id.
        tol: How far a direction may be from Snell's or the mirror's and still be one.
    """
    jobs: Dict[str, List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
    kinds: Dict[int, List[Optional[str]]] = {}
    for r in records:
        names = r.path
        kinds[r.ray_id] = [None] * len(names)
        for j, name in enumerate(names):
            i = j + 1                                       # the event's index (0 is the birth)
            if name not in faces or i + 1 >= len(r.directions):
                continue
            jobs.setdefault(name, []).append((r.ray_id, j, r.points[i], _unit(r.directions[i:i + 1])[0],
                                              _unit(r.directions[i + 1:i + 2])[0], wavelengths.get(r.ray_id, 0.55)))
    for name, rows in jobs.items():
        got = _kinds_at(faces[name], np.array([x[2] for x in rows]), np.array([x[3] for x in rows]),
                        np.array([x[4] for x in rows]), np.array([x[5] for x in rows]), tol)
        for (rid, j, *_), k in zip(rows, got):
            kinds[rid][j] = k
    return {rid: tuple(v) for rid, v in kinds.items()}


def bare_glass(profile: Dict[str, Any], keep: Iterable[str] = ()) -> Dict[str, Any]:
    """A profile whose spans with no mechanism are bare glass (``refract``), as the 2D scene traces them.

    The bridge builds a span with no mechanism (a blocker: a rim, a flange's side) as an absorbing face
    (`C-BRIDGE-01`); the 2D engine refracts and reflects at every glass edge that has no finish. For a
    stray-light comparison the 3D solid must be the 2D one: this copy says so explicitly, and the bridge's
    mapping is unchanged. ``keep`` names spans to leave absorbing (a face painted black).
    """
    import copy  # noqa: PLC0415

    kept = set(keep)
    out = copy.deepcopy(profile)
    for sp in out["spans"]:
        if sp.get("mechanism") is None and sp.get("short_label") not in kept:
            sp["mechanism"] = "refract"
    return out


#: How far Optiland's Harvey-Shack table reaches in β (``harvey_shack._BETA_MAX``); a ray reaches β ≤ 1.
OPTILAND_BETA_MAX = 2.0


def lobe_in_hemisphere(l0: float, g: float, beta_max: float = OPTILAND_BETA_MAX, points: int = 4096) -> float:
    """The share of an ABg lobe about the normal that falls within the hemisphere (β ≤ 1).

    Optiland tabulates the lobe to ``beta_max`` and gives a sample beyond β = 1 no weight, so a face
    scatters ``scatter_fraction`` times this share into the hemisphere at normal incidence (less at oblique
    incidence, where the lobe is off centre).
    """
    beta = np.linspace(0.0, beta_max, points)
    radial = 2.0 * np.pi * beta / (1.0 + (beta / l0) ** g)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (radial[1:] + radial[:-1]) * np.diff(beta))])
    return float(np.interp(1.0, beta, cdf) / cdf[-1])


def harvey_face(face: Any, finish: Any, *, n: float, wavelength_um: float = 0.55) -> Dict[str, Any]:
    """Give a solid's face a rough finish, as Optiland's ``HarveyShackBSDF``.

    The lobe is the finish's Harvey model as ABg (``abg_from_harvey``: l0 = l, g = -s), centred on the ray
    Fresnel's branch chose (``transmissive_fraction`` 1). ``scatter_fraction`` is the transmitted TIS at
    normal incidence (Schaub eq. 3.28) over the lobe's share within the hemisphere (`lobe_in_hemisphere`),
    so that at normal incidence the face scatters its TIS into the hemisphere, as `C-MFG-13` integrates it
    [assumed: one probability per face, whatever the angle and the branch]. Returns what was set.

    Args:
        face: A face of a bridge solid (``solid.face(label)``), a refractive component.
        finish: A ``HarveyFinish`` (``sigma_angstrom``, ``l``, ``s``) of the 2D scene.
        n: The solid's index.
        wavelength_um: The wavelength the TIS is taken at.
    """
    from optiland.nonsequential.bsdf import HarveyShackBSDF  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.manufacturing.scatter import (  # noqa: PLC0415
        abg_from_harvey, harvey_b0, tis)

    t = tis(float(finish.sigma_angstrom), float(wavelength_um), float(n))
    b0 = harvey_b0(t, float(finish.l), float(finish.s))
    conv = abg_from_harvey(b0, float(finish.l), float(finish.s))
    reach = lobe_in_hemisphere(conv.l0, conv.g)
    fraction = min(t / reach, 1.0)
    face.bsdf = HarveyShackBSDF(conv.b0, conv.l0, conv.g, transmissive_fraction=1.0)
    face.scatter_fraction = fraction
    return {"face": str(face.name), "tis": float(t), "lobe_in_hemisphere": reach, "scatter_fraction": fraction,
            "b0": conv.b0, "l0": conv.l0, "g": conv.g, "abg_vs_harvey_max_ratio": conv.max_ratio,
            "wavelength_um": float(wavelength_um), "n": float(n),
            "assumed": "one scatter probability per face: the transmitted TIS at normal incidence"}


def stray_paths_3d(events: Any, design: Iterable[Iterable[Any]], *, emitted: float = 1.0,
                   detected: Optional[float] = None, faces: Optional[Dict[str, Any]] = None) -> StrayScan3D:
    """The rays of an Optiland event log that reached a detector, grouped by the faces they met.

    Args:
        events: ``result.ray_paths["events"]`` of a trace run with ``record_paths=True``.
        design: The design paths, as face names (`design_faces`) or (face, kind) steps (`design_events`).
        emitted: The sources' flux (``result.total_flux_in``), for the shares.
        detected: ``result.total_flux_detected``, to check that the paths add up to it.
        faces: The solids' faces by log name (`faces_of`): with them each event gets its kind, and a path is
            matched by face and kind.

    Raises:
        ValueError: No design path.
    """
    paths_design = tuple(_steps(d) for d in design)
    if not paths_design:
        raise ValueError("design names no path")
    records = [r for r in split_rays(events) if r.end == DETECTOR]
    kinds: Dict[int, Tuple[Optional[str], ...]] = {}
    if faces:
        ev = np.asarray(events)
        wl = {int(i): float(w) for i, w in zip(ev["ray_id"], ev["wavelength"])}
        kinds = event_kinds(records, faces, wl)
    groups: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[float]] = {}
    for r in records:
        k = r.path.index("")                                 # the detector hit
        key_faces = tuple(r.path[:k])
        key_kinds = tuple(str(x) for x in kinds[r.ray_id][:k]) if faces else ()
        flux = float(r.flux[k + 1])                          # the events after the birth
        g = groups.setdefault((key_faces, key_kinds), [0.0, 0])
        g[0] += flux
        g[1] += 1
    out = []
    for (fs, ks), (flux, n) in groups.items():
        steps = tuple(zip(fs, [k if k in KINDS else None for k in ks] if ks else [None] * len(fs)))
        order = min(len(steps) - _lcs(steps, d) for d in paths_design)
        is_design = any(len(steps) == len(d) and all(_same(x, y) for x, y in zip(steps, d)) for d in paths_design)
        kind = "design" if is_design else ("direct" if order == 0 else "stray")
        out.append(Path3D(fs, flux, flux / emitted if emitted else 0.0, int(n), order, kind, ks))
    out.sort(key=lambda p: -p.flux)
    return StrayScan3D(float(emitted), None if detected is None else float(detected), paths_design, tuple(out))


__all__ = ["KINDS", "Path3D", "StrayScan3D", "bare_glass", "design_events", "design_faces", "event_kinds", "faces_of",
           "harvey_face", "lobe_in_hemisphere", "stray_paths_3d"]
