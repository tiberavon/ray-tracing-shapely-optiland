"""
Python-specific module: freeform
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
FREEFORM -- glass solids with free-form B-spline height-field faces
===============================================================================
``FreeformPlateSolid`` closes a free-form surface into a solid Optiland can
trace: the surface (the library's ``BSplineSurface``, read as its dict, so
this module imports nothing of the library) as the top over its rectangle
[x0, x1] x [y0, y1], a bottom (flat at a height, or a second B-spline height
field over the same rectangle: a lenslet array on both faces), and four flat
sides on the rectangle's edges, each cut to the top's and the bottom's edge
curves (C-BRIDGE-20).

The top is a ``BSplineSurfaceGeometry``: exact, and with ``heights`` given as
a tensor it is differentiable in its control heights under Optiland's
TorchBackend. The sides are ``PolygonPlaneGeometry``: their top edge follows
the surface's edge curve at ``edge_samples`` points per knot span, and the
chord between them; they are built once and do not follow the heights as an
optimiser moves them (a ray through a side near the top sees the chord).

``FreeformLensSolid`` is a lens with no sides: two B-spline height fields
meeting on a thin edge, each trimmed to the edge's outline in (x, y) (an SMS
3D lens, fitted to its design points).

Every face is a refracting glass face (outside VACUUM), its n_geom into the
solid. The solid's frame is the surface's: (x, y) the domain, z the height,
placed by ``cs`` like ExtrudedPolygonSolid (every face's coordinate system
refers to it).
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Union

import numpy as np

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import VACUUM
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.components.compound import CompoundComponent
from optiland.nonsequential.components.geometry.analytic.plane import FinitePlaneGeometry
from optiland.nonsequential.components.refractive import RefractiveComponent

from .geometry import BSplineSurfaceGeometry, PolygonPlaneGeometry

#: Points a side of the grid on which a B-spline bottom is checked to lie below the top.
BOTTOM_CHECK_GRID = 65

#: Face names, in the order ``surfaces`` gives them.
PLATE_FACES = ("TOP", "BOTTOM", "SIDE_X-", "SIDE_X+", "SIDE_Y-", "SIDE_Y+")


def _polygon_face(points_world: np.ndarray, cs: CoordinateSystem) -> PolygonPlaneGeometry:
    translation, rotation = _get_transform(cs)
    local = (points_world - translation) @ rotation
    if np.abs(local[:, 2]).max() > 1e-9 * max(1.0, float(np.abs(points_world).max())):
        raise AssertionError("a side's outline is not in its plane")    # a placement error of this module
    return PolygonPlaneGeometry(local[:, :2])


class FreeformPlateSolid(CompoundComponent):
    """A glass plate: a B-spline top, a flat or B-spline bottom, four flat sides.

    Register it with the scene's component registry, as ExtrudedPolygonSolid:

        plate = FreeformPlateSolid("F", surface.to_dict(), -2.0, glass)
        scene.component_registry.add(plate.name, plate)

    Attributes:
        surface: The surface dict the top was built from.
        bottom_surface: The bottom's surface dict; None for a flat bottom.
        bottom_z: The flat bottom's height; None for a B-spline bottom.
        top: The top's BSplineSurfaceGeometry.
    """

    def __init__(
        self,
        name: str,
        surface: Dict[str, Any],
        bottom: Union[float, Dict[str, Any]],
        interior_material,
        *,
        heights=None,
        cs: Optional[CoordinateSystem] = None,
        name_prefix: str = "",
        edge_samples: int = 8,
        coating=None,
    ) -> None:
        """Build the six faces.

        Args:
            name: Registry name.
            surface: The top, as ``BSplineSurface.to_dict()`` gives it.
            bottom: The flat bottom's height, below every control height of
                the top; or a second surface dict over the same rectangle,
                below the top at every point of a BOTTOM_CHECK_GRID grid
                over it (a lens whose rim is higher than its centre's
                bottom).
            interior_material: NSQMaterial inside the plate.
            heights: Control heights replacing the dict's (a tensor with
                ``requires_grad`` to optimise them; the sides keep the dict's).
            cs: Where the plate stands; None: the surface frame is the world's.
            name_prefix: Put before every face's component name (``F.TOP``).
            edge_samples: Points per knot span along each side's top (and
                bottom) edge.
            coating: An Optiland coating on every face, in place of the bare
                Fresnel split (``SimpleCoating(1.0, 0.0)``: no reflection but
                total internal, as a 2D glass with ``partial_reflect`` off).

        Raises:
            ValueError: If the bottom is not below every control height, a
                bottom surface's rectangle is not the top's, or a surface is
                not a ``bspline_sag`` dict.
        """
        self._name = name
        self.surface = surface
        top = BSplineSurfaceGeometry.from_dict(surface, heights=heights, flip=True)   # n_geom down, into the glass
        c = np.asarray(surface["heights"], dtype=float)
        if isinstance(bottom, dict):
            self.bottom_surface, self.bottom_z = bottom, None
            bottom_geom = BSplineSurfaceGeometry.from_dict(bottom)             # n_geom up, into the glass
            if not np.allclose(bottom_geom.domain, top.domain, rtol=0.0,
                               atol=1e-12 * max(1.0, float(np.abs(top.domain).max()))):
                raise ValueError(f"the bottom's rectangle {bottom_geom.domain} is not the top's {top.domain}.")
            (gx0, gx1), (gy0, gy1) = top.domain
            gx, gy = (a.ravel() for a in np.meshgrid(np.linspace(gx0, gx1, BOTTOM_CHECK_GRID),
                                                     np.linspace(gy0, gy1, BOTTOM_CHECK_GRID)))
            gap = BSplineSurfaceGeometry.from_dict(surface).sag(gx, gy) - bottom_geom.sag(gx, gy)
            if not gap.min() > 0.0:
                k = int(np.argmin(gap))
                raise ValueError(f"the bottom must lie below the top: at ({gx[k]:.4g}, {gy[k]:.4g}) it is "
                                 f"{-gap[k]:.4g} above it.")
        else:
            self.bottom_surface, self.bottom_z = None, float(bottom)
            if not self.bottom_z < c.min():
                raise ValueError(f"the bottom (z = {self.bottom_z}) must lie below every control height "
                                 f"(the lowest is {c.min()}).")
        self.top = top
        (x0, x1), (y0, y1) = top.domain
        dict_top = BSplineSurfaceGeometry.from_dict(surface)      # the sides follow the dict's heights

        def edge(values):
            values = np.unique(values)
            return np.concatenate([np.linspace(a, b, edge_samples, endpoint=False) for a, b in
                                   zip(values[:-1], values[1:])] + [values[-1:]])

        if self.bottom_surface is None:
            def zbottom(x, y):
                return np.full(np.size(x), self.bottom_z)
            ys, xs = edge(top.knots_y), edge(top.knots_x)
        else:
            zbottom = bottom_geom.sag
            ys = edge(np.concatenate([top.knots_y, bottom_geom.knots_y]))
            xs = edge(np.concatenate([top.knots_x, bottom_geom.knots_x]))
        sides = {}
        for label, x_side, rot in (("SIDE_X-", x0, math.pi / 2), ("SIDE_X+", x1, -math.pi / 2)):
            xv = np.full(ys.size, x_side)
            pts = np.vstack([np.column_stack([xv, ys, zbottom(xv, ys)]),
                             np.column_stack([xv, ys, dict_top.sag(xv, ys)])[::-1]])
            face_cs = CoordinateSystem(x=x_side, ry=rot)                # local +z into the plate
            sides[label] = (face_cs, _polygon_face(pts, face_cs))
        for label, y_side, rot in (("SIDE_Y-", y0, -math.pi / 2), ("SIDE_Y+", y1, math.pi / 2)):
            yv = np.full(xs.size, y_side)
            pts = np.vstack([np.column_stack([xs, yv, zbottom(xs, yv)]),
                             np.column_stack([xs, yv, dict_top.sag(xs, yv)])[::-1]])
            face_cs = CoordinateSystem(y=y_side, rx=rot)
            sides[label] = (face_cs, _polygon_face(pts, face_cs))
        if self.bottom_surface is None:
            bottom_face = (CoordinateSystem(x=0.5 * (x0 + x1), y=0.5 * (y0 + y1), z=self.bottom_z),
                           FinitePlaneGeometry(width=x1 - x0, height=y1 - y0))    # local +z up, into the plate
        else:
            bottom_face = (CoordinateSystem(), bottom_geom)
        faces = {"TOP": (CoordinateSystem(), top), "BOTTOM": bottom_face, **sides}
        self._faces = {label: RefractiveComponent(face_cs, geom, material_front=VACUUM,
                                                  material_back=interior_material, name=name_prefix + label,
                                                  coating=coating)
                       for label, (face_cs, geom) in faces.items()}
        self.name_prefix = name_prefix
        self._cs = CoordinateSystem() if cs is None else cs
        if cs is not None:
            for surface_ in self.surfaces:
                surface_.cs.reference_cs = cs

    @property
    def name(self) -> str:
        return self._name

    @property
    def surfaces(self):
        return [self._faces[label] for label in PLATE_FACES]

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._cs

    def face(self, label: str):
        """One face by its name in PLATE_FACES (with or without the prefix)."""
        bare = label[len(self.name_prefix):] if self.name_prefix and label.startswith(self.name_prefix) else label
        if bare not in self._faces:
            raise KeyError(f"{self._name!r} has no face {label!r}; it has {PLATE_FACES}.")
        return self._faces[bare]


#: A lens's face names, in the order ``surfaces`` gives them.
LENS_FACES = ("TOP", "BOTTOM")


class FreeformLensSolid(CompoundComponent):
    """A glass lens of two free-form faces meeting on a thin edge: two B-spline
    height fields, each trimmed to the edge's outline in (x, y) (C-BRIDGE-20).

    The top is above the bottom inside the outline and the two meet on it;
    there is no side. Each face is a trimmed ``BSplineSurfaceGeometry``: a ray
    meets the top only where its (x, y) is inside the outline, so a ray in the
    glass does not see the faces' extensions over the rest of their
    rectangles. Every face is a refracting glass face (outside VACUUM), its
    n_geom into the lens. Placed by ``cs`` as FreeformPlateSolid.

    Attributes:
        top_surface, bottom_surface: The faces' surface dicts.
        outline: The trim, (m, 2).
        top, bottom: The faces' BSplineSurfaceGeometry.
    """

    def __init__(
        self,
        name: str,
        top: Dict[str, Any],
        bottom: Dict[str, Any],
        outline,
        interior_material,
        *,
        cs: Optional[CoordinateSystem] = None,
        name_prefix: str = "",
        coating=None,
    ) -> None:
        """Build the two faces.

        Args:
            name: Registry name.
            top, bottom: The faces, as ``BSplineSurface.to_dict()`` gives them;
                each rectangle must hold the outline.
            outline: The edge's (x, y), a simple polygon, (m, 2).
            interior_material: NSQMaterial inside the lens.
            cs: Where the lens stands; None: the faces' frame is the world's.
            name_prefix: Put before every face's component name (``L.TOP``).
            coating: An Optiland coating on both faces (as FreeformPlateSolid).

        Raises:
            ValueError: If the outline is not a simple polygon inside both
                rectangles, or the top is not above the bottom inside it.
        """
        self._name = name
        self.top_surface, self.bottom_surface = top, bottom
        self.outline = np.asarray(outline, dtype=float)
        self.top = BSplineSurfaceGeometry.from_dict(top, flip=True, trim=self.outline)    # n_geom down, into the glass
        self.bottom = BSplineSurfaceGeometry.from_dict(bottom, trim=self.outline)          # n_geom up, into the glass
        import shapely  # noqa: PLC0415

        inner = shapely.Polygon(self.outline).point_on_surface()
        if not self.top.sag(inner.x, inner.y)[0] > self.bottom.sag(inner.x, inner.y)[0]:
            raise ValueError(f"the top is not above the bottom inside the outline (at {inner.x:.4g}, {inner.y:.4g}).")
        self._faces = {label: RefractiveComponent(CoordinateSystem(), geom, material_front=VACUUM,
                                                  material_back=interior_material, name=name_prefix + label,
                                                  coating=coating)
                       for label, geom in (("TOP", self.top), ("BOTTOM", self.bottom))}
        self.name_prefix = name_prefix
        self._cs = CoordinateSystem() if cs is None else cs
        if cs is not None:
            for surface_ in self.surfaces:
                surface_.cs.reference_cs = cs

    @property
    def name(self) -> str:
        return self._name

    @property
    def surfaces(self):
        return [self._faces[label] for label in LENS_FACES]

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._cs

    def face(self, label: str):
        """One face by its name in LENS_FACES (with or without the prefix)."""
        bare = label[len(self.name_prefix):] if self.name_prefix and label.startswith(self.name_prefix) else label
        if bare not in self._faces:
            raise KeyError(f"{self._name!r} has no face {label!r}; it has {LENS_FACES}.")
        return self._faces[bare]


__all__ = ["LENS_FACES", "PLATE_FACES", "FreeformLensSolid", "FreeformPlateSolid"]
