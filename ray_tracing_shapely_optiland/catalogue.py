"""
Python-specific module: catalogue -- a named catalogue glass, from Optiland's catalogue, for the 2D scene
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
Catalogue glass
===============================================================================
The core's 2D glasses take one index. A designer names a glass instead: a
vendor's catalogue glass at the light's wavelength. This module reads it from
Optiland's catalogue (`optiland.materials.Material`, the refractiveindex.info
data), which this distribution already depends on, so the core takes no new
dependency:

- `catalogue_glass(name, catalog)`: the glass as a record: its name and
  catalogue, n_d (587.56 nm), ν_d, its spectral range, its thermal expansion
  where the data has it, and the data file it came from;
- `index_at(name, wavelength_nm, catalog)`: its index at a wavelength;
- the block `catalogue_index`: the same in a graph, wired into a prism's
  ``n_prism`` or a glass's ``n``.

**Exact names only.** Optiland matches a name loosely and warns; a near
match here is refused, with the name Optiland suggests, so a typo never
traces another glass. **A wavelength outside the data's range is refused**:
Optiland clamps it and returns the edge's index.
===============================================================================
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import JSON, NUMBER, TEXT, BlockTypeError, Quantity

#: The d line, nm (helium), at which a catalogue gives n_d and ν_d.
D_LINE_NM = 587.5618


class CatalogueError(ValueError):
    """A catalogue glass that cannot be given as asked, with the reason."""


def _material(name: str, catalog: str) -> Any:
    from optiland.materials import Material  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = Material(name, catalog)
        except ValueError as exc:
            raise CatalogueError(f"{catalog}: {exc}") from None
    if str(m.name).casefold() != name.casefold():
        raise CatalogueError(f"{catalog} has no glass named {name!r}; the nearest is {m.name!r}. Name it exactly")
    return m


def _n(m: Any, wavelength_nm: float) -> float:
    lo, hi = m.spectral_range()
    um = float(wavelength_nm) / 1000.0
    if not lo <= um <= hi:
        raise CatalogueError(f"{m.name}: {wavelength_nm:g} nm is outside its data, {lo * 1000:g}-{hi * 1000:g} nm")
    return float(m.n(um)[0])


def catalogue_glass(name: str, catalog: str = "schott") -> Dict[str, Any]:
    """The catalogue glass ``name`` as a record.

    Returns:
        ``{"name", "catalog", "n_d", "nu_d", "range_nm": (low, high), "cte_per_k" (None where the data has
        none), "source"}``.

    Raises:
        CatalogueError: no glass of that exact name in ``catalog``.
    """
    m = _material(name, catalog)
    lo, hi = m.spectral_range()
    cte = getattr(m, "thermal_expansion", None)
    return {"name": str(m.name), "catalog": catalog, "n_d": _n(m, D_LINE_NM), "nu_d": float(m.abbe()[0]),
            "range_nm": (lo * 1000.0, hi * 1000.0), "cte_per_k": None if cte is None else float(cte),
            "source": f"Optiland's catalogue, {m.filename.replace(chr(92), '/').split('/database/')[-1]}"}


def index_at(name: str, wavelength_nm: float, catalog: str = "schott") -> float:
    """The index of catalogue glass ``name`` at ``wavelength_nm``.

    Raises:
        CatalogueError: no such glass, or a wavelength outside its data.
    """
    return _n(_material(name, catalog), wavelength_nm)


@block(inputs={"glass": (TEXT, "the glass's catalogue name, exactly: N-BK7, N-SF10, F2, ..."),
               "catalog": (TEXT, "the catalogue: schott, ohara, hoya, cdgm, sumita, ..."),
               "wavelength": (Quantity("nm"), "the light's wavelength; 587.56 nm is the d line")},
       outputs={"n": (NUMBER, "the glass's index at that wavelength, for a prism's n_prism or a glass's n"),
                "glass_data": (JSON, "the glass: n_d, ν_d, its range, its thermal expansion, its data file")})
def catalogue_index(glass: str, catalog: str = "schott", wavelength: float = D_LINE_NM) -> Dict[str, Any]:
    """A catalogue glass's index at the light's wavelength, from Optiland's catalogue.

    Raises:
        BlockTypeError: no glass of that exact name, or a wavelength outside its data, with the reason.
    """
    try:
        return {"n": index_at(glass, wavelength, catalog), "glass_data": catalogue_glass(glass, catalog)}
    except CatalogueError as exc:
        raise BlockTypeError(f"catalogue_index: {exc}") from None


__all__: List[str] = ["CatalogueError", "D_LINE_NM", "catalogue_glass", "catalogue_index", "index_at"]
