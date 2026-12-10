"""
Python-specific module: grooved -- mirrors of revolution cut into radial 90-degree V grooves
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
GROOVED -- a mirror of revolution with radial V grooves (Chaves 12.7; C-RETRO-01)
===============================================================================
A groove of two mirrors at a right angle, its edge along t, the mirror's normal n between them, and
s = t x n across it. A ray that meets both walls leaves as from the smooth mirror, then turned over
across the groove (eq. 12.11):

    r = i - 2 (i.n) n - 2 (i.s) s.

On a mirror of revolution with grooves down its meridians, s points round the axis. Light in a
meridian plane does not notice; light beside it comes back on the other side of the plane, so an
off-axis point's image goes round the axis: a ring (Fig. 12.86).

**The grooves are taken as small** beside everything else: the mirror is the smooth surface and only
the direction of the reflected ray is the groove's. So there is nothing to mesh, and no groove count.

**Some light meets one wall only.** With a = |i.n| and b = |i.s|, psi = atan(b / a) is how far the ray
leans across the groove. Of the rays that fall on a groove a share tan(psi) meets only the far wall
(all of them past 45 degrees), and leaves along

    r = i + (a + b) (n - sign(i.s) s).

``single="walls"`` (the default) sends that share, drawn ray by ray, that way; ``single="law"`` sends
all by eq. 12.11, the book's idealisation. A ray that meets two walls loses to both.

**Without metal**, in glass of index m, both walls reflect totally when a + b < sqrt(2 (1 - 1/m^2)).
`GroovedReflective.report` says what share of the light does, and what share met one wall.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.components.reflective import ReflectiveComponent, resolve_reflectance
from optiland.nonsequential.rng import EventSlot

#: What becomes of the light that meets one wall (module docstring).
SINGLE = ("walls", "law")


def groove_directions(i: np.ndarray, n: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, 3) unit directions ``i`` met by grooves of normals ``n`` (towards the light) and across-directions
    ``s``: the direction after two walls (eq. 12.11), after one, and the share that meets only one."""
    a, b = -np.sum(i * n, axis=1), np.sum(i * s, axis=1)
    two = i + 2.0 * a[:, None] * n - 2.0 * b[:, None] * s
    one = i + (a + np.abs(b))[:, None] * (n - np.sign(b)[:, None] * s)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(b == 0.0, 0.0, np.minimum(1.0, np.abs(b) / np.abs(a)))
    return two, one, share


class GroovedReflective(ReflectiveComponent):
    """A `ReflectiveComponent` of revolution about its own z axis, cut into radial grooves.

    Args:
        cs, geometry, reflectance: `ReflectiveComponent`'s.
        single: One of `SINGLE`.
        **kwargs: `ReflectiveComponent`'s (``material_front``, ``name``, ...). No BSDF.

    Attributes:
        hits: What the last traces met: a list of (a, b, flux) arrays. `report` reads it, `clear` empties it.
    """

    def __init__(self, cs: Any, geometry: Any, reflectance: Any, *, single: str = "walls", **kwargs: Any) -> None:
        if single not in SINGLE:
            raise ValueError(f"single is one of {SINGLE}, got {single!r}")
        if kwargs.get("bsdf") is not None:
            raise ValueError("a grooved mirror takes no BSDF")
        super().__init__(cs, geometry, reflectance, **kwargs)
        self.single = single
        self.hits: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def interact(self, rays, t, normals, hit_mask, rng, bsdf_ir, n_geom, sampling=None, forced_branch=None) -> None:
        hit = to_numpy(hit_mask).astype(bool)
        i = np.stack([to_numpy(v) for v in (rays.L, rays.M, rays.N)], axis=1)
        ray_id, bounce, flux = (to_numpy(v).copy() for v in (rays.ray_id, rays.bounce, rays.flux))
        super().interact(rays, t, normals, hit_mask, rng, bsdf_ir, n_geom, sampling, forced_branch)
        k = np.flatnonzero(hit)
        if not len(k):
            return
        n = to_numpy(normals)[k]
        centre, turn = _get_transform(self.cs)
        axis = np.asarray(turn, dtype=float)[:, 2]
        p = np.stack([to_numpy(v)[k] for v in (rays.x, rays.y, rays.z)], axis=1) - np.asarray(centre, dtype=float)
        s = np.cross(axis, p)
        size = np.linalg.norm(s, axis=1, keepdims=True)
        # on the axis there is no round: a groove edge-on, along the ray's own plane
        s = np.where(size > 1e-12, s / np.where(size > 1e-12, size, 1.0), 0.0)
        two, one, share = groove_directions(i[k], n, s)
        self.hits.append((-np.sum(i[k] * n, axis=1), np.abs(np.sum(i[k] * s, axis=1)), flux[k]))
        lone = np.zeros(len(k), dtype=bool)
        if self.single == "walls":
            lone = rng.uniform(ray_id, bounce, EventSlot.SCATTER_BRANCH)[k] < share
        new = np.where(lone[:, None], one, two)
        out = np.stack([to_numpy(v).copy() for v in (rays.L, rays.M, rays.N)], axis=1)
        out[k] = new / np.linalg.norm(new, axis=1, keepdims=True)
        rays.L, rays.M, rays.N = (be.array(out[:, j]) for j in range(3))
        # the second wall's loss
        both = np.zeros(len(hit), dtype=bool)
        both[k] = ~lone
        second = be.array(both)
        R = resolve_reflectance(self.reflectance, rays.wavelength)
        if hasattr(self, "book_loss"):      # Optiland 0.6.3 keeps no account of a mirror's loss
            self.book_loss(rays.flux, 1.0 - R, second)
        rays.flux = rays.flux * be.where(second, R, be.ones_like(R))

    def clear(self) -> None:
        """Forget the hits."""
        self.hits = []

    def report(self, index: float = 1.0) -> Dict[str, float]:
        """Of the power that met the grooves: ``single``, the share that meets one wall only, and ``total``, the
        share that both walls would reflect totally with no metal, the light being in glass of this index.

        Raises:
            ValueError: Nothing has met them.
        """
        if not self.hits:
            raise ValueError("no light has met the grooves")
        a, b, w = (np.concatenate(v) for v in zip(*self.hits))
        _, _, share = groove_directions(np.column_stack([b, -a]), np.tile([0.0, 1.0], (len(a), 1)),
                                        np.tile([1.0, 0.0], (len(a), 1)))
        limit = math.sqrt(2.0 * (1.0 - 1.0 / index ** 2))
        return {"single": float(np.average(share, weights=w)), "total": float(np.average(a + b < limit, weights=w))}


def groove(component: Any, label: str, *, single: str = "walls") -> GroovedReflective:
    """Cut grooves into one mirror face of a revolved solid or sheet, in place.

    Args:
        component: A `RevolvedProfileSolid` or `RevolvedProfileSheet`.
        label: The face's short label; it must reflect.
        single: One of `SINGLE`.

    Returns:
        The face.

    Raises:
        KeyError: No such face.
        ValueError: It is not a mirror, or is grooved already.
    """
    old = component.face(label)
    if not isinstance(old, ReflectiveComponent) or isinstance(old, GroovedReflective):
        raise ValueError(f"face {label!r} of {component.name!r} is not a smooth mirror")
    new = GroovedReflective(old.cs, old.geometry, old.reflectance, single=single, material_front=old.material_front,
                            name=old.name)
    component._faces[label] = new
    component._labels[id(new)] = label
    volume = getattr(component, "volume", None)
    if volume is not None:
        volume.boundary = [new if f is old else f for f in volume.boundary]
    return new


__all__ = ["GroovedReflective", "SINGLE", "groove", "groove_directions"]
