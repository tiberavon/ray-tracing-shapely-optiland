"""
Python-specific module: span_scatter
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
A span's scatter, carried to its face; a solid that would absorb every ray,
refused (C-BRIDGE-24)
===============================================================================
From C-PROFILE-01 schema 1.6 a span says how its face scatters (``scatter``):

    {"model": "lambertian", "fraction", "transmissive_fraction"}
        Optiland's LambertianBSDF, ``scatter_fraction`` = fraction
    {"model": "harvey", "sigma_angstrom", "l", "s"[, "wavelength_um"]}
        stray_3d.harvey_face: Optiland's HarveyShackBSDF, its scatter fraction
        from the roughness's TIS at the solid's index
    {"model": "tabulated", "path", "fraction", "transmissive_fraction"}
        Optiland's TabulatedBSDF on the measured table; a relative path is
        relative to ``base_dir`` (the profile's folder)

`apply_span_scatter` sets them on a built solid's faces. A face that absorbs
(``mechanism`` null) cannot scatter: such a span is refused, not ignored.

A span with ``mechanism`` null builds as an absorbing face, as declared. A
solid none of whose spans refracts or reflects lets no light in or out; that
is never what a profile of glass means (it is how one exported without
mechanisms reads), so `check_transmitting` refuses it, naming the fix. The
absorbing spans of any solid are named in its ``build_report``.
===============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping

#: The scatter models a span may declare.
SCATTER_MODELS = ("lambertian", "harvey", "tabulated")


def absorbing_spans(profile: Mapping[str, Any]) -> List[str]:
    """The labels of the spans that build as absorbing faces (``mechanism`` null)."""
    return [sp.get("short_label") or f"span_{sp['index_start']}" for sp in profile["spans"]
            if sp.get("mechanism") is None]


def check_transmitting(profile: Mapping[str, Any], what: str) -> None:
    """Refuse a solid whose every span absorbs.

    Raises:
        ValueError: Every span has ``mechanism`` null, with the reason and the fix.
    """
    spans = profile.get("spans") or []
    if spans and all(sp.get("mechanism") is None for sp in spans):
        raise ValueError(
            f"{what}: every span of the profile has mechanism null, so every face would absorb and no ray "
            "would enter or leave the solid (C-BRIDGE-24). Declare the mechanisms in 2D (the element's edge "
            "roles), set them in the profile (\"refract\" for bare glass), or use "
            "stray_3d.bare_glass(profile), which makes the undeclared spans refract.")


def _scatter_n(interior_material: Any, wavelength_um: float) -> float:
    from optiland.nonsequential._utils import as_float  # noqa: PLC0415
    return float(as_float(interior_material.n(wavelength_um)))


def apply_span_scatter(faces: Mapping[str, Any], profile: Mapping[str, Any], interior_material: Any, *,
                       base_dir: Any = None) -> Dict[str, Dict[str, Any]]:
    """Give each face its span's declared scatter; what was set, by label.

    Args:
        faces: The built faces, {label: component}, in the profile's span order.
        profile: The profile they were built from.
        interior_material: The solid's material (a Harvey lobe's TIS needs its index).
        base_dir: Where a relative table path is found (the profile's folder); None: the working folder.

    Raises:
        ValueError: An unknown model, a scatter on an absorbing span, or a fraction outside [0, 1].
    """
    out: Dict[str, Dict[str, Any]] = {}
    for sp, (label, face) in zip(profile["spans"], faces.items()):
        spec = sp.get("scatter")
        if not spec:
            continue
        model = spec.get("model")
        if model not in SCATTER_MODELS:
            raise ValueError(f"span {label!r}: scatter model {model!r} is not one of {SCATTER_MODELS}")
        if sp.get("mechanism") is None:
            raise ValueError(f"span {label!r} absorbs (mechanism null) and cannot scatter: declare its mechanism")
        if model == "harvey":
            from types import SimpleNamespace  # noqa: PLC0415

            from .stray_3d import harvey_face  # noqa: PLC0415
            wl = float(spec.get("wavelength_um", 0.55))
            finish = SimpleNamespace(sigma_angstrom=spec["sigma_angstrom"], l=spec["l"], s=spec["s"])
            out[label] = {"model": model, **harvey_face(face, finish, n=_scatter_n(interior_material, wl),
                                                        wavelength_um=wl)}
            continue
        fraction = float(spec["fraction"])
        forward = float(spec.get("transmissive_fraction", 0.0))
        if not (0.0 <= fraction <= 1.0 and 0.0 <= forward <= 1.0):
            raise ValueError(f"span {label!r}: fraction and transmissive_fraction are in [0, 1], got {spec}")
        if model == "lambertian":
            from optiland.nonsequential.bsdf.lambertian import LambertianBSDF  # noqa: PLC0415
            face.bsdf = LambertianBSDF(reflectance_value=1.0, transmissive_fraction=forward)
            out[label] = {"model": model, "scatter_fraction": fraction, "transmissive_fraction": forward}
        else:
            from optiland.nonsequential.bsdf.tabulated import TabulatedBSDF  # noqa: PLC0415
            path = Path(spec["path"])
            if not path.is_absolute() and base_dir is not None:
                path = Path(base_dir) / path
            face.bsdf = TabulatedBSDF(path, transmissive_fraction=forward)
            out[label] = {"model": model, "path": str(path), "scatter_fraction": fraction,
                          "transmissive_fraction": forward}
        face.scatter_fraction = fraction
    return out


def build_report(profile: Mapping[str, Any], scatter: Mapping[str, Any]) -> Dict[str, Any]:
    """What a solid was built with that a reader should know: its absorbing faces and its scattering ones."""
    return {"absorbing": absorbing_spans(profile), "scattering": dict(scatter)}


__all__ = ["SCATTER_MODELS", "absorbing_spans", "apply_span_scatter", "build_report", "check_transmitting"]
