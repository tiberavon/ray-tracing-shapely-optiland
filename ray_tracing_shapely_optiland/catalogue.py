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
- `catalogue_material(name, catalog)`: the Optiland material itself, for a
  sequential lens;
- `printed_glass(name, indices, source=...)`: a glass that is not in the
  catalogue (an old one, withdrawn), held at the indices a source prints for
  it: exact at the printed wavelengths, linear between them, refused outside
  them (Optiland's `DataMaterial`). Its name says it is printed, and where;
- `band_material(name, band_um, reference=...)`: a crystal or other material
  of Optiland's database for a band outside the visible (germanium, silicon,
  zinc selenide in the thermal infrared), with the data set named, refused
  unless its data covers the whole band. Optiland's default data set for a
  name can stop in the near infrared (germanium's at 0.83 µm) and then gives
  one edge index across the thermal band, without a warning;
- the block `catalogue_index`: the same in a graph, wired into a prism's
  ``n_prism`` or a glass's ``n``.

**Exact names only.** Optiland matches a name loosely and warns, and a near
match keeps the name asked for while loading another glass's data (``F6`` in
Schott's catalogue loads SF6). Here the match is strict: a near match is
refused, with the glass Optiland would have loaded, so a typo or an obsolete
name never traces another glass. **A wavelength outside the data's range is refused**:
Optiland clamps it and returns the edge's index.
===============================================================================
"""

from __future__ import annotations

import warnings
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import JSON, NUMBER, TEXT, BlockTypeError, Quantity

#: The d line, nm (helium), at which a catalogue gives n_d and ν_d.
D_LINE_NM = 587.5618


class CatalogueError(ValueError):
    """A catalogue glass that cannot be given as asked, with the reason."""


def _material(name: str, catalog: str) -> Any:
    # Strict, by Optiland's own rule: a near match keeps the name asked for and loads another glass's
    # data (``F6`` in Schott's catalogue loads SF6), so the loaded name cannot show it (KW-OPTILAND-11).
    # The policy as Optiland's enum, not its string: a string is accepted and kept, and `Material.to_dict` (so
    # material equality, and `GhostAnalysis`'s path check) then fails on it.
    from optiland.materials import MatchPolicy, Material  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return Material(name, catalog=catalog, match_policy=MatchPolicy.STRICT)
        except ValueError as exc:
            try:
                near = Material(name, catalog=catalog, match_policy=MatchPolicy.BEST)
            except ValueError:
                raise CatalogueError(f"{catalog}: {exc}") from None
    stem = near.filename.replace(chr(92), "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    raise CatalogueError(f"{catalog} has no glass named {name!r}; the nearest is {stem!r}. Name it exactly")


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


def catalogue_material(name: str, catalog: str = "schott") -> Any:
    """The catalogue glass ``name`` as an Optiland material, for a sequential ``Optic``.

    Raises:
        CatalogueError: no glass of that exact name in ``catalog``.
    """
    return _material(name, catalog)


def printed_glass(name: str, indices: Mapping[float, float], *, source: str) -> Any:
    """A glass held at the indices a source prints for it, as an Optiland material for a sequential ``Optic``.

    Exact at the printed wavelengths, linear between them; a wavelength outside them is refused when traced. For a
    glass the catalogue no longer holds, where a lens listing prints its indices at the lens's own wavelengths.

    Args:
        name: The glass's name, as printed.
        indices: Wavelength (µm) to index, at least two.
        source: Where the indices are printed (a book's figure, a data sheet); kept in the material's metadata
            and in its name.

    Raises:
        CatalogueError: fewer than two points, a wavelength repeated or not positive, an index under 1 or not
            finite, or no source.
    """
    from optiland.materials.data import DataMaterial  # noqa: PLC0415
    if not source or not str(source).strip():
        raise CatalogueError(f"{name}: a printed glass names its source")
    pts = sorted((float(w), float(n)) for w, n in indices.items())
    if len(pts) < 2:
        raise CatalogueError(f"{name}: a printed glass needs at least two wavelengths, got {len(pts)}")
    waves = [w for w, _ in pts]
    if any(not (w > 0.0 and w < float("inf")) for w in waves) or len(set(waves)) != len(waves):
        raise CatalogueError(f"{name}: wavelengths must be positive, finite and distinct, got {waves}")
    if any(not (n >= 1.0 and n < float("inf")) for _, n in pts):
        raise CatalogueError(f"{name}: indices must be finite and at least 1, got {[n for _, n in pts]}")
    return DataMaterial.from_samples(waves, [n for _, n in pts], name=f"{name} (printed: {source})",
                                     metadata={"glass": name, "source": str(source), "printed": [list(p) for p in pts]})


def band_material(name: str, band_um: Sequence[float], *, reference: Optional[str] = None) -> Any:
    """Optiland's material ``name`` from data set ``reference`` (its default when None), for a sequential
    ``Optic`` used over the band ``band_um`` (its wavelengths, µm, any order).

    Raises:
        CatalogueError: no such material or data set, an empty band, or data that does not cover the band,
            with the data set's file and range (Optiland would hold the edge's index beyond it).
    """
    from optiland.materials import Material  # noqa: PLC0415
    waves = [float(w) for w in band_um]
    if not waves or any(not (w > 0.0 and math.isfinite(w)) for w in waves):
        raise CatalogueError(f"{name}: a band is one or more positive wavelengths, got {list(band_um)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = Material(name, reference=reference) if reference else Material(name)
        except ValueError as exc:
            raise CatalogueError(f"{name}: {exc}") from None
    lo, hi = (float(x) for x in m.spectral_range())
    if min(waves) < lo or max(waves) > hi:
        src = m.filename.replace(chr(92), "/").split("/database/")[-1]
        raise CatalogueError(f"{name} ({src}): its data runs {lo:g}-{hi:g} µm, not over {min(waves):g}-"
                             f"{max(waves):g} µm; name a reference whose data covers the band")
    return m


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


__all__: List[str] = ["CatalogueError", "D_LINE_NM", "catalogue_glass", "catalogue_index", "catalogue_material",
                       "index_at", "printed_glass", "band_material"]
