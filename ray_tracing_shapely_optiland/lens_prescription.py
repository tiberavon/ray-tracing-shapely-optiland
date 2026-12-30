"""
Python-specific module: lens_prescription -- the core's lens record as an Optiland Optic, and an Optic read back as one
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
The lens record and Optiland (P-LENS-PRESCRIPTION)
===============================================================================
The core's `LensPrescription` is the one record of a lens; an Optiland
``Optic`` is a view of it. This module is the map both ways:

- `optic_of(prescription)`: the record as an ``Optic`` (at its first position
  when it has positions: `LensPrescription.at` picks another);
- `prescription_of(optic)`: any ``Optic`` the bridge's builders make, read
  back as a record. Every builder is so an adapter into the record:
  ``optic_of(prescription_of(builder(...)))`` is the builder's lens again,
  surface by surface (``C-IMG-47``; the record itself is ``C-IMG-46``).

What the record cannot hold is refused by name, never dropped: a surface
type other than a sphere, plane, conic, even asphere or paraxial surface, a
material other than air, a catalogue glass, a named material, printed
indices, an Abbe glass with Buchdahl's model, an index alone, Sweatt's
model or a dispersion formula, a field off the y axis, a physical aperture other than a circle, an
aperture of another kind. The image surface's medium is not read (it changes
no ray); `optic_of` gives it the last medium, as `imaging.prescription_optic`
does.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.prescription import (LensPrescription, Medium, PrescriptionError,
                                                                       PrescriptionSurface)

#: The record's aperture kinds as Optiland names them.
_APERTURE_TO_OPTILAND = {"epd": "EPD", "image_f_number": "imageFNO", "object_na": "objectNA",
                         "stop_diameter": "float_by_stop_size"}
_APERTURE_FROM_OPTILAND = {v: k for k, v in _APERTURE_TO_OPTILAND.items()}


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.ravel(np.asarray(be.to_numpy(x), dtype=float))[0])


# --- record to Optic -------------------------------------------------------------------------------------------

def material_of(medium: Optional[Medium]) -> Any:
    """A record's medium as an Optiland material (None for air).

    Raises:
        CatalogueError: a catalogue glass or named material the catalogues do not hold exactly.
    """
    if medium is None:
        return None
    k = medium.kind
    if k == "catalogue":
        from .catalogue import catalogue_material  # noqa: PLC0415
        return catalogue_material(medium.glass, medium.catalogue)
    if k == "reference":
        from optiland.materials import Material  # noqa: PLC0415
        return Material(medium.glass, reference=medium.reference)
    if k == "printed":
        from .catalogue import printed_glass  # noqa: PLC0415
        return printed_glass(medium.glass, dict(medium.indices), source=medium.source)
    if k == "model":
        from .imaging import abbe_glass  # noqa: PLC0415
        return abbe_glass(medium.n, medium.v)
    if k == "sweatt":
        from .imaging import SweattMaterial  # noqa: PLC0415
        return SweattMaterial(medium.sweatt)
    if k == "formula":
        from .imaging import FormulaMaterial  # noqa: PLC0415
        return FormulaMaterial(medium)
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    return IdealMaterial(n=float(medium.n))


def _surface_kw(s: PrescriptionSurface, index: int) -> Dict[str, Any]:
    kw: Dict[str, Any] = {"index": index}
    if s.focal_length is not None:
        kw.update(surface_type="paraxial", f=float(s.focal_length))
    else:
        kw["radius"] = float(s.radius)
        if s.conic:
            kw["conic"] = float(s.conic)
        if any(s.aspheric):
            kw.update(surface_type="even_asphere", coefficients=[float(a) for a in s.aspheric])
    if s.mirror:
        kw["material"] = "mirror"
    elif s.medium is not None:
        kw["material"] = material_of(s.medium)
    if s.placement is not None:
        x, y, z, rx, ry, rz = s.placement
        kw.update(x=float(x), y=float(y), z=float(z), rx=math.radians(rx), ry=math.radians(ry), rz=math.radians(rz))
    else:
        kw["thickness"] = float(s.thickness)
    return kw


def optic_of(prescription: LensPrescription) -> Any:
    """The record as an Optiland ``Optic``; a record with positions is built at its first (`LensPrescription.at`).

    Raises:
        CatalogueError: a glass the catalogues do not hold exactly.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    from optiland.physical_apertures import RadialAperture  # noqa: PLC0415
    p = prescription.at(0) if prescription.positions else prescription
    finite = math.isfinite(p.object_distance)
    o = Optic(name=p.name or None)
    obj: Dict[str, Any] = {"index": 0}
    if p.placed:
        obj["z"] = p.surfaces[0].placement[2] - float(p.object_distance) if finite else -np.inf
    else:
        obj["thickness"] = float(p.object_distance) if finite else np.inf
    if p.object_medium is not None:
        obj["material"] = material_of(p.object_medium)
    o.surfaces.add(**obj)
    for i, s in enumerate(p.surfaces, start=1):
        kw = _surface_kw(s, i)
        if i == p.stop:
            kw["is_stop"] = True
        o.surfaces.add(**kw)
        if s.placement is not None:
            o.surfaces[i].thickness = float(s.thickness)    # the nominal layout a placed surface was moved from
    n = len(p.surfaces)
    if p.image is not None:
        kw = _surface_kw(p.image, n + 1)
        kw.pop("material", None)
        kw.pop("thickness", None)
    else:
        kw = {"index": n + 1}
    last = p.surfaces[-1].medium
    if last is not None:
        kw["material"] = material_of(last)
    o.surfaces.add(**kw)
    for k, s in enumerate(list(p.surfaces) + ([p.image] if p.image is not None else []), start=1):
        if s.semi_diameter is not None:
            o.surfaces[k].aperture = RadialAperture(r_max=float(s.semi_diameter))
    kind, value = p.aperture
    o.set_aperture(aperture_type=_APERTURE_TO_OPTILAND[kind], value=float(value))
    o.fields.set_type(field_type="object_height" if finite else "angle")
    weights = p.field_weights or (1.0,) * len(p.fields)
    vig = p.vignetting or ((0.0, 0.0),) * len(p.fields)
    for value, w, (vx, vy) in zip(p.fields, weights, vig):
        o.fields.add(y=float(value), vx=float(vx), vy=float(vy), weight=float(w))
    ww = p.wavelength_weights or (1.0,) * len(p.wavelengths_um)
    for w, wt in zip(p.wavelengths_um, ww):
        o.wavelengths.add(value=float(w), is_primary=abs(w - p.primary_um) <= 1e-12, weight=float(wt))
    return o


# --- Optic to record --------------------------------------------------------------------------------------------

def _is_air(material: Any) -> bool:
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    return isinstance(material, IdealMaterial) and abs(_f(material.index) - 1.0) < 1e-12 and not _f(material.absorp)


def medium_of(material: Any, where: str = "a material") -> Optional[Medium]:
    """An Optiland material as a record's medium (None for air).

    Raises:
        PrescriptionError: a material the record cannot hold.
    """
    from optiland.materials import AbbeMaterial, IdealMaterial, Material  # noqa: PLC0415
    from optiland.materials.data import DataMaterial  # noqa: PLC0415
    if material is None or _is_air(material):
        return None
    if type(material).__name__ == "SweattMaterial":
        return Medium(sweatt=float(material.k_per_um))
    if type(material).__name__ == "FormulaMaterial":
        return material.record
    if isinstance(material, IdealMaterial):
        if _f(material.absorp):
            raise PrescriptionError(f"{where}: an ideal material with absorption")
        return Medium(n=_f(material.index))
    if isinstance(material, AbbeMaterial):
        if material.model_name != "buchdahl":
            raise PrescriptionError(f"{where}: an Abbe glass with the {material.model_name!r} model; the record holds "
                                    "Buchdahl's")
        return Medium(n=_f(material.index), v=_f(material.abbe))
    if isinstance(material, DataMaterial):
        meta = getattr(material, "metadata", None) or {}
        if "printed" in meta:
            return Medium(glass=str(meta["glass"]), indices=tuple((float(w), float(n)) for w, n in meta["printed"]),
                          source=str(meta["source"]))
        raise PrescriptionError(f"{where}: a data material that printed_glass did not make")
    if isinstance(material, Material):
        catalog = getattr(material, "_catalog", None)
        if catalog:
            return Medium(glass=str(material.name), catalogue=str(catalog))
        reference = getattr(material, "reference", None)
        if reference:
            return Medium(glass=str(material.name), reference=str(reference))
        raise PrescriptionError(f"{where}: {material.name} has neither a catalogue nor a reference")
    raise PrescriptionError(f"{where}: a {type(material).__name__}, which the record cannot hold")


def _is_mirror(surf: Any) -> bool:
    model = getattr(surf, "interaction_model", None)
    return bool(getattr(surf, "is_reflective", False) or getattr(model, "is_reflective", False))


def _geometry(surf: Any, k: int) -> Dict[str, Any]:
    g = surf.geometry
    kind = type(g).__name__
    model = getattr(surf, "interaction_model", None)
    if type(model).__name__ == "ThinLensInteractionModel":
        if kind != "Plane":
            raise PrescriptionError(f"surface {k}: a paraxial surface on a {kind}")
        return {"focal_length": _f(model.f)}
    if type(model).__name__ not in ("RefractiveReflectiveModel", "NoneType"):
        raise PrescriptionError(f"surface {k}: a {type(model).__name__}; the record holds refraction, reflection "
                                "and paraxial surfaces")
    if kind == "Plane":
        return {"radius": math.inf}
    if kind == "StandardGeometry":
        return {"radius": _f(g.radius), "conic": _f(getattr(g, "k", 0.0) or 0.0)}
    if kind == "EvenAsphere":
        coeffs = [_f(c) for c in g.coefficients]
        while coeffs and coeffs[-1] == 0.0:
            coeffs.pop()
        return {"radius": _f(g.radius), "conic": _f(getattr(g, "k", 0.0) or 0.0), "aspheric": tuple(coeffs)}
    raise PrescriptionError(f"surface {k} is a {kind}: the record holds spheres, planes, conics, even aspheres and "
                            "paraxial surfaces")


def _semi_diameter(surf: Any, k: int) -> Optional[float]:
    ap = getattr(surf, "aperture", None)
    if ap is None:
        return None
    if type(ap).__name__ != "RadialAperture" or _f(getattr(ap, "r_min", 0.0)):
        raise PrescriptionError(f"surface {k}: a {type(ap).__name__}; the record holds a circular clear aperture")
    return _f(ap.r_max)


def _placement(surf: Any) -> tuple:
    cs = surf.geometry.cs
    return (_f(cs.x), _f(cs.y), _f(cs.z), math.degrees(_f(cs.rx)), math.degrees(_f(cs.ry)), math.degrees(_f(cs.rz)))


def prescription_of(optic: Any, *, name: str = "") -> LensPrescription:
    """An Optiland ``Optic`` read back as the record: a coaxial lens by thicknesses, a lens with any surface off
    its axis (decentred or tilted) by every surface's placement. Its name is ``name``, else the optic's own.

    Raises:
        PrescriptionError: anything the record cannot hold (see the module docstring), by name.
    """
    import optiland.backend as be  # noqa: PLC0415
    s = optic.surfaces
    n = s.num_surfaces
    if n < 3:
        raise PrescriptionError("an optic with no surface between object and image")
    z = np.ravel(be.to_numpy(s.positions))
    placements = [_placement(s[k]) for k in range(1, n)]
    off_axis = any(abs(v) > 0.0 for pl in placements for v in (pl[0], pl[1], pl[3], pl[4], pl[5]))
    surfaces: List[PrescriptionSurface] = []
    obj_medium = medium_of(s[0].material_post, "the object space")
    before = obj_medium
    for k in range(1, n - 1):
        surf = s[k]
        mirror = _is_mirror(surf)
        medium = before if mirror else medium_of(surf.material_post, f"surface {k}")
        kw = _geometry(surf, k)
        surfaces.append(PrescriptionSurface(thickness=_f(surf.thickness), medium=medium,
                                            mirror=mirror, semi_diameter=_semi_diameter(surf, k),
                                            placement=placements[k - 1] if off_axis else None, **kw))
        before = medium
    img = s[n - 1]
    gimg = _geometry(img, n - 1)
    image: Optional[PrescriptionSurface] = None
    sd = _semi_diameter(img, n - 1)
    if off_axis or gimg != {"radius": math.inf} or sd is not None:
        image = PrescriptionSurface(semi_diameter=sd, placement=placements[-1] if off_axis else None, **gimg)
    object_distance = float(z[1] - z[0]) if math.isfinite(float(z[0])) else math.inf
    ap = optic.aperture
    if ap.ap_type not in _APERTURE_FROM_OPTILAND:
        raise PrescriptionError(f"an aperture of kind {ap.ap_type!r}; the record holds {sorted(_APERTURE_TO_OPTILAND)}")
    ftype = type(optic.fields.field_definition).__name__
    fields = list(optic.fields.fields)
    if any(_f(f.x) for f in fields):
        raise PrescriptionError("a field off the y axis; the record holds fields along y")
    if ftype not in ("AngleField", "ObjectHeightField"):
        raise PrescriptionError(f"fields of type {ftype}; the record holds angles and object heights")
    values = tuple(_f(f.y) for f in fields)
    fw = tuple(float(f.weight) for f in fields)
    vig = tuple((_f(f.vx), _f(f.vy)) for f in fields)
    waves = list(optic.wavelengths.wavelengths)
    ww = tuple(float(w.weight) for w in waves)
    primary = next(float(w.value) for w in waves if w.is_primary)
    return LensPrescription(surfaces=tuple(surfaces), stop=int(s.stop_index), aperture=(_APERTURE_FROM_OPTILAND[
                                ap.ap_type], float(_f(ap.value))),
                            wavelengths_um=tuple(float(w.value) for w in waves), primary_um=primary,
                            field_angles_deg=values if ftype == "AngleField" else (),
                            field_heights=values if ftype == "ObjectHeightField" else (),
                            object_distance=object_distance, object_medium=obj_medium, image=image,
                            field_weights=() if all(w == 1.0 for w in fw) else fw,
                            vignetting=() if all(v == (0.0, 0.0) for v in vig) else vig,
                            wavelength_weights=() if all(w == 1.0 for w in ww) else ww,
                            name=name or str(getattr(optic, "name", None) or ""))


__all__ = ["material_of", "medium_of", "optic_of", "prescription_of"]
