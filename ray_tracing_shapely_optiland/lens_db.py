"""
Python-specific module: lens_db -- a lens's tables in SQLite, filled on demand from its record, for an agent's SQL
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
The lens database (P-LENS-DATABASE)
===============================================================================
A designer reads a lens through tables: per surface, per field and colour,
per ray. The questions are joins and rankings over them ("which surface makes
most of the coma, and which cancels it"). So a lens is given to an agent as
an SQLite database of thirteen tables, queried by the core's read-only SQL
machinery (`agentic_db.execute_query`, the same as the 2D and 3D databases).

`LensDatabase(prescription, spec=None, chief="paraxial")` builds nothing at first. A table is
filled the first time a query names it, so a costly trace is paid only when
it is wanted. `describe()` lists every table, its columns, whether it is
filled and, if a table could not be filled for this lens, why. Its Seidel
tables trace the chief ray through the paraxial stop's centre, or aimed at
the real stop's centre (``chief="aimed"``), as a program that aims its chief
ray prints them (``C-IMG-29``).

**The database adds no number of its own.** Each table is filled by a
function that already exists, and says which (``C-IMG-48``):

| Table | Filled by |
|---|---|
| ``lens`` | `imaging.paraxial_summary`, Optiland's pupils, the core table's invariant, `lens_stress` |
| ``surfaces`` | the record (`lens_prescription.prescription_of`), the glasses' indices, Optiland's semi-apertures |
| ``paraxial`` | the core's `seidel_table_of`, at each wavelength |
| ``aberrations`` | the core's `seidel_table_of` (order 3, book sign), `lens_buchdahl.buchdahl_table` (orders 3, 5, 7) |
| ``real_rays`` | Optiland's real trace of a stated sampling |
| ``field_metrics`` | `lens_design.rms_spot`, `lens_evaluation.rms_wavefront`, the core's `strehl_from_rms`, `lens_operating.distortion_by_field`, `lens_merit.focal_lines`, Optiland's `RelativeIllumination` |
| ``mtf`` | `lens_evaluation.mtf_at` at stated shares of the cutoff |
| ``foci`` | `lens_colour.paraxial_foci`, `best_foci`, `zonal_foci` |
| ``stress`` | the core's `stress.weighted_power`, `lens_stress.n_sin_i` |
| ``merit_items`` | `lens_blocks.lens_merit` (a lens with its specification) |
| ``tolerances`` | `lens_tolerance.sensitivity` at stated limits |
| ``ghosts`` | `lens_ghosts.first_order_table` |
| ``configurations`` | the record's positions |

Units: mm, µm for wavelengths and spots, degrees, waves at the row's own
wavelength. Fields are the record's: ``field_index`` from 0, ``field`` its
value (degrees or mm), ``hy`` the normalised field.
===============================================================================
"""

from __future__ import annotations

import math
import re
import sqlite3
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ray_tracing_shapely.analysis.agentic_db import execute_query

#: The real-ray sampling: per field and wavelength, the chief ray, a meridional fan and a sagittal half-fan.
RAY_PUPIL: Tuple[Tuple[float, float], ...] = ((0.0, 0.0), (0.0, -1.0), (0.0, -0.5), (0.0, 0.5), (0.0, 1.0),
                                              (0.5, 0.0), (1.0, 0.0))
#: The MTF's frequencies, as shares of the incoherent cutoff 1/(λ F/#) at the primary wavelength.
MTF_SHARES: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)
#: The zones of `foci`'s zonal rows (relative pupil heights).
ZONES: Tuple[float, ...] = (0.7071, 1.0)
#: The limits of `tolerances`, each applied alone (`lens_tolerance.TOLERANCE_KEYS`).
TOLERANCE_LIMITS: Dict[str, float] = {"radius_percent": 0.1, "thickness": 0.05, "index": 0.0005}
#: How `tolerances` reads the criterion: the book's back-focus compensator, the primary wavelength, on axis and at
#: the full field, three pupil rings (the lens's own fields and wavelengths take minutes).
TOLERANCE_OPTIONS: Dict[str, Any] = {"fields": ((0.0, 0.0), (0.0, 1.0)), "num_rays": 3, "compensator": "back_focus"}


@dataclass(frozen=True)
class Table:
    """One table: what a row is, its columns (name, SQL type, meaning), what fills it, and whether it is slow."""

    name: str
    row: str
    columns: Tuple[Tuple[str, str, str], ...]
    source: str
    slow: bool = False


#: The chief rays a database's Seidel tables can be traced with.
CHIEF_RAYS = ("paraxial", "aimed")


def _cols(*specs: str) -> Tuple[Tuple[str, str, str], ...]:
    out = []
    for s in specs:
        name, kind, meaning = s.split("|", 2)
        out.append((name.strip(), kind.strip(), meaning.strip()))
    return tuple(out)


TABLES: Dict[str, Table] = {t.name: t for t in (
    Table("lens", "the lens", _cols(
        "name|TEXT|the lens's name", "efl|REAL|effective focal length, mm", "bfd|REAL|last surface to paraxial focus, mm",
        "f_number|REAL|paraxial working F-number at infinite conjugates (Optiland's FNO)",
        "epd|REAL|entrance-pupil diameter, mm", "entrance_pupil_z|REAL|entrance pupil from the first surface, mm",
        "exit_pupil_diameter|REAL|mm", "exit_pupil_z|REAL|exit pupil from the image surface, mm",
        "invariant|REAL|Lagrange invariant, the core table's (book sign), mm",
        "total_track|REAL|first surface to image, mm", "petzval_radius|REAL|thick-lens Petzval radius, mm (null: not read)",
        "object_distance|REAL|object to first surface, mm (null: at infinity)", "stop|INTEGER|stop surface, from 1",
        "surfaces|INTEGER|surfaces between object and image", "primary_um|REAL|primary wavelength, µm",
        "citation|TEXT|the source the lens is cited from (a published design); null: none"),
        "imaging.paraxial_summary, Optiland's EPD/EPL/XPD/XPL, seidel_table_of's invariant, lens_stress, the "
        "record's citation"),
    Table("surfaces", "surface", _cols(
        "surface|INTEGER|from 1", "radius|REAL|mm (null: a plane)", "curvature|REAL|1/mm", "conic|REAL|Optiland's k",
        "a4|REAL|the h⁴ aspheric term (0: none)", "thickness|REAL|to the next vertex, mm (the last: to the image)",
        "medium|TEXT|what follows the surface (air, a glass and its catalogue, n=..., mirror)",
        "n|REAL|index after the surface at the primary wavelength (without sign)",
        "v|REAL|(n_d - 1)/(n_F - n_C) of the medium after (null: air or a mirror)",
        "semi_diameter|REAL|the record's clear semi-diameter, mm (null: unlimited)",
        "ray_semi_diameter|REAL|Optiland's semi-aperture from the marginal and chief rays, mm",
        "stop|INTEGER|1 at the stop", "mirror|INTEGER|1 for a mirror",
        "paraxial_focal_length|REAL|a paraxial surface's focal length, mm (null otherwise)"),
        "the record, Optiland's materials and semi-apertures"),
    Table("paraxial", "surface × ray (marginal, chief) × wavelength", _cols(
        "surface|INTEGER|from 1", "ray|TEXT|marginal or chief", "wavelength_um|REAL|µm",
        "y|REAL|height at the surface, mm", "u|REAL|slope before the surface (paraxial angle)",
        "u_prime|REAL|slope after the surface", "i|REAL|paraxial angle of incidence, u + c·y",
        "n|REAL|index before, signed after a mirror", "n_prime|REAL|index after, signed after a mirror"),
        "seidel_table_of (the core) at each wavelength, the chief ray through the paraxial stop's centre or aimed "
        "(the database's chief)"),
    Table("aberrations", "surface × term × order (× wavelength for colour)", _cols(
        "surface|INTEGER|from 1", "term|TEXT|S_I..S_V, C_L, C_T; W040, W131, W222, W220, W311, dW020, dW111; "
        "Buchdahl's SA3, CMA3, AST3, PTZ3, DIS3, SA5, CMA5, ... SA7",
        "aberration_order|INTEGER|3, 5 or 7", "convention|TEXT|seidel_sum, wave_coefficient or buchdahl",
        "part|TEXT|sphere, aspheric or total (a Seidel sum's base sphere and its asphere, listed apart)",
        "value|REAL|the coefficient", "unit|TEXT|mm, waves or mm (Buchdahl, transverse at mu = 1)",
        "wavelength_um|REAL|the wavelength it is read at (waves are of it)"),
        "seidel_table_of (book sign, the database's chief ray) and lens_buchdahl.buchdahl_table", slow=False),
    Table("real_rays", "sampled ray × surface", _cols(
        "ray_id|INTEGER|the ray", "field_index|INTEGER|from 0", "field|REAL|the record's field value",
        "hy|REAL|normalised field", "wavelength_um|REAL|µm", "px|REAL|normalised pupil x", "py|REAL|normalised pupil y",
        "surface|INTEGER|from 1; the last is the image", "x|REAL|mm", "y|REAL|mm", "z|REAL|mm",
        "l|REAL|direction cosine on x after the surface", "m|REAL|direction cosine on y", "n|REAL|direction cosine on z",
        "clipped|INTEGER|1 when an aperture stopped the ray"),
        "Optiland's trace_generic of the sampling RAY_PUPIL at every field and wavelength"),
    Table("field_metrics", "field × wavelength (and the polychromatic row, wavelength_um null)", _cols(
        "field_index|INTEGER|from 0", "field|REAL|the record's value", "hy|REAL|normalised field",
        "wavelength_um|REAL|µm; null for the polychromatic row",
        "rms_spot_um|REAL|RMS spot radius about its centroid, µm (null: a ray lost)",
        "rms_wavefront_waves|REAL|RMS wavefront, tilt and piston removed, waves", "strehl|REAL|exp(-(2π σ)²) (Maréchal)",
        "distortion_pct|REAL|real against paraxial chief-ray height, % (primary only)",
        "s_focus_mm|REAL|sagittal focal line from the image plane, mm (primary, off axis)",
        "t_focus_mm|REAL|tangential focal line from the image plane, mm", "relative_illumination|REAL|Optiland's, 1 on axis"),
        "lens_design.rms_spot, lens_evaluation.rms_wavefront, strehl_from_rms, lens_operating.distortion_by_field, "
        "lens_merit.focal_lines, Optiland's RelativeIllumination", slow=True),
    Table("mtf", "field × azimuth × frequency × focus", _cols(
        "field_index|INTEGER|from 0", "hy|REAL|normalised field", "azimuth|TEXT|T (tangential) or S (sagittal)",
        "frequency_lpmm|REAL|lp/mm", "cutoff_share|REAL|the frequency over the cutoff 1/(λ F/#)",
        "focus_mm|REAL|defocus from the image plane, mm", "modulation|REAL|0..1",
        "wavelength_um|REAL|µm (the primary)"),
        "lens_evaluation.mtf_at (Optiland's FFT MTF) at MTF_SHARES of the cutoff", slow=True),
    Table("foci", "wavelength × kind", _cols(
        "wavelength_um|REAL|µm", "kind|TEXT|paraxial, best (least RMS spot on axis) or zonal",
        "zone|REAL|relative pupil height of a zonal focus (null otherwise)", "z_mm|REAL|from the image surface, mm",
        "rms_spot_um|REAL|the on-axis RMS spot at a best focus, µm (null otherwise)"),
        "lens_colour.paraxial_foci, best_foci (searched over 2 mm plus twice the farthest paraxial focus), zonal_foci at "
        "ZONES"),
    Table("stress", "surface", _cols(
        "surface|INTEGER|from 1", "weighted_power|REAL|n'u' - nu of the marginal ray (core stress.weighted_power)",
        "power_share|REAL|weighted_power over n'u' at the image",
        "n_sin_i_marginal|REAL|real marginal ray's n sin I (null: a surface that does not refract)",
        "n_sin_i_chief|REAL|real full-field chief ray's", "n_sin_i_upper|REAL|full-field upper rim ray's",
        "n_sin_i_lower|REAL|full-field lower rim ray's"),
        "seidel_table_of's surfaces with stress.weighted_power; lens_stress.n_sin_i"),
    Table("merit_items", "merit category", _cols(
        "category|TEXT|image quality, packaging, distortion, first order (Sasián eq. 11.2)", "value|REAL|its merit",
        "weight|REAL|its weight", "share|REAL|its share of the merit function squared (the shares add up to 1)"),
        "lens_blocks.lens_merit (needs the lens's specification)", slow=True),
    Table("tolerances", "perturbation", _cols(
        "label|TEXT|Optiland's perturbation label (the parameter and surface)", "key|TEXT|the tolerance kind",
        "minus|REAL|the minus limit", "plus|REAL|the plus limit",
        "change_minus|REAL|criterion change at the minus limit, waves (mean RMS wavefront, back focus compensated)",
        "change_plus|REAL|criterion change at the plus limit, waves", "nominal|REAL|the criterion, waves"),
        "lens_tolerance.sensitivity at TOLERANCE_LIMITS, each alone, read as TOLERANCE_OPTIONS says", slow=True),
    Table("ghosts", "surface pair", _cols(
        "first_surface|INTEGER|the later surface the light reflects from first (the image surface, numbered after the last, reflects too)", "second_surface|INTEGER|the earlier one it reflects from next",
        "ghost_mm|REAL|ghost image from the image plane, mm", "pupil_mm|REAL|its pupil, mm",
        "f_number|REAL|its F-number", "blur_mm|REAL|its blur on the image plane (marginal height), mm"),
        "lens_ghosts.first_order_table"),
    Table("configurations", "position × space", _cols(
        "position|INTEGER|from 0", "label|TEXT|the position's label", "surface|INTEGER|the space after it (0: the object)",
        "thickness|REAL|mm"),
        "the record's positions"),
)}


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.ravel(np.asarray(be.to_numpy(x), dtype=float))[0])


def _arr(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(x), dtype=float)


def _num(x: Any) -> Any:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


class LensDatabase:
    """A lens's thirteen tables in an in-memory SQLite database, each filled on first use (see the module).

    Args:
        prescription: the lens's record (`LensPrescription`).
        spec: its `lens_design.Specification`, for ``merit_items``; None leaves that table empty, with the reason.
        name: what the ``lens`` table calls it.
        chief: the chief ray of the Seidel tables (``paraxial``, ``aberrations``, the invariant): ``paraxial``,
            through the paraxial stop's centre, or ``aimed``, started where the real chief ray that crosses the
            real stop's centre enters the lens, as a design program that aims its chief ray prints it.

    Raises:
        ValueError: a chief ray not paraxial or aimed.
    """

    def __init__(self, prescription: Any, spec: Any = None, name: str = "", chief: str = "paraxial") -> None:
        from .lens_prescription import optic_of  # noqa: PLC0415
        self.prescription = prescription
        self.spec = spec
        self.name = name or prescription.name
        if chief not in CHIEF_RAYS:
            raise ValueError(f"a chief ray is paraxial or aimed, got {chief!r}")
        self.chief = chief
        self.optic = optic_of(prescription)
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        for t in TABLES.values():
            cols = ", ".join(f"{c} {k}" for c, k, _ in t.columns)
            self.conn.execute(f'CREATE TABLE "{t.name}" ({cols})')
        self.filled: Dict[str, Optional[str]] = {}       # table -> None (filled) or why it could not be
        self._cache: Dict[str, Any] = {}

    # --- what the agent sees ----------------------------------------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        """Every table: what a row is, its columns with meanings, what fills it, whether it is slow, and its state
        (``not filled yet``, ``filled`` with its row count, or ``could not be filled`` with the reason)."""
        out = {}
        for t in TABLES.values():
            if t.name not in self.filled:
                state: Dict[str, Any] = {"state": "not filled yet: the first query that names it fills it"}
            elif self.filled[t.name] is None:
                n = self.conn.execute(f'SELECT COUNT(*) FROM "{t.name}"').fetchone()[0]
                state = {"state": "filled", "row_count": n}
            else:
                state = {"state": "could not be filled", "reason": self.filled[t.name]}
            out[t.name] = {"one_row_per": t.row, "filled_by": t.source, "slow": t.slow,
                           "columns": [{"name": c, "type": k, "meaning": m} for c, k, m in t.columns], **state}
        return out

    def tables_in(self, sql: str) -> List[str]:
        """The tables a query names."""
        words = set(re.findall(r"[A-Za-z_]+", sql.lower()))
        return [t for t in TABLES if t in words]

    def query(self, sql: str, max_rows: int = 200) -> Dict[str, Any]:
        """Fill the tables the query names, then run it read-only (`agentic_db.execute_query`).

        Raises:
            ValueError: not a single SELECT.
            sqlite3.OperationalError: an SQL error.
        """
        for t in self.tables_in(sql):
            self.fill(t)
        out = execute_query(self.conn, sql, max_rows=max_rows)
        empty = [t for t in self.tables_in(sql) if self.filled.get(t)]
        if empty:
            out["unfilled"] = {t: self.filled[t] for t in empty}
        return out

    def fill(self, table: str) -> Optional[str]:
        """Fill one table if not yet; returns None when it holds its rows, or why it could not be filled."""
        if table not in TABLES:
            raise ValueError(f"no table {table!r}; tables: {', '.join(TABLES)}")
        if table in self.filled:
            return self.filled[table]
        filler: Callable[[], List[Tuple[Any, ...]]] = getattr(self, f"_fill_{table}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows = filler()
        except Exception as e:  # noqa: BLE001 -- a table that cannot be read for this lens says why, never breaks
            self.filled[table] = f"{type(e).__name__}: {e}"
            return self.filled[table]
        cols = TABLES[table].columns
        marks = ", ".join("?" for _ in cols)
        self.conn.executemany(f'INSERT INTO "{table}" VALUES ({marks})',
                              [tuple(_num(v) if isinstance(v, (float, np.floating)) else v for v in r) for r in rows])
        self.conn.commit()
        self.filled[table] = None
        return None

    # --- shared pieces -------------------------------------------------------------------------------------------

    @property
    def _p(self) -> Any:
        return self.prescription

    def _hy(self) -> List[float]:
        f = list(self._p.fields)
        top = max((abs(v) for v in f), default=0.0)
        return [0.0 if top == 0.0 else v / top for v in f]

    def _indices(self, w: float) -> List[float]:
        k = len(self._p.surfaces)
        return [float(v) for v in _arr(self.optic.surfaces.n(w)).ravel()[:k + 1]]

    def _table(self, w: float) -> Any:
        """The core's Seidel table at wavelength ``w`` (full field, the database's chief ray), with C_L and C_T from
        the shortest and longest wavelengths when there are two or more."""
        key = f"table:{w}"
        if key not in self._cache:
            from ray_tracing_shapely.optical_elements.imaging.seidel_tables import seidel_table_of  # noqa: PLC0415
            waves = self._p.wavelengths_um
            dn = None
            if len(waves) > 1:
                lo, hi = min(waves), max(waves)
                dn = [a - b for a, b in zip(self._indices(lo), self._indices(hi))]
            self._cache[key] = seidel_table_of(self._p, indices=self._indices(w), dn=dn,
                                               aimed=self.chief == "aimed")
        return self._cache[key]

    # --- the fillers ----------------------------------------------------------------------------------------------

    def _fill_lens(self) -> List[Tuple[Any, ...]]:
        from .imaging import paraxial_summary  # noqa: PLC0415
        o, p = self.optic, self._p
        s = paraxial_summary(o)
        try:
            from .lens_stress import lens_stress  # noqa: PLC0415
            petzval = lens_stress(o)["petzval_radius"]
        except ValueError:
            petzval = None
        try:
            invariant = self._table(p.primary_um).invariant
        except ValueError:
            invariant = None
        pa = o.paraxial
        return [(self.name, s["efl"], s["bfd"], s["fno"], _f(pa.EPD()), _f(pa.EPL()), _f(pa.XPD()), _f(pa.XPL()),
                 invariant, s["total_track"], petzval, p.object_distance, p.stop, len(p.surfaces), p.primary_um,
                 p.citation)]

    def _fill_surfaces(self) -> List[Tuple[Any, ...]]:
        from .imaging import C_LINE_UM, D_LINE_UM, F_LINE_UM  # noqa: PLC0415
        o, p = self.optic, self._p
        try:
            o.update_paraxial()                          # sets the semi-apertures; a placed lens may refuse it
            sized = True
        except Exception:  # noqa: BLE001 - Optiland's paraxial refusals have no common base
            sized = False
        w = p.primary_um
        n_w = self._indices(w)
        rows = []
        for i, s in enumerate(p.surfaces, start=1):
            v = None
            if s.medium is not None and not s.mirror:
                m = o.surfaces[i].material_post
                try:
                    nd, nf, nc = (_f(m.n(x)) for x in (D_LINE_UM, F_LINE_UM, C_LINE_UM))
                    v = (nd - 1.0) / (nf - nc) if nf != nc else None
                except ValueError:                       # a material with no data at the visible lines
                    v = None
            medium = "mirror" if s.mirror else ("air" if s.medium is None else str(s.medium))
            rows.append((i, None if math.isinf(s.radius) else s.radius, s.curvature, s.conic,
                         s.aspheric[1] if len(s.aspheric) > 1 else 0.0, s.thickness, medium, n_w[i], v,
                         s.semi_diameter, _f(getattr(o.surfaces[i], "semi_aperture", math.nan) or math.nan) if sized else None,
                         int(i == p.stop), int(s.mirror), s.focal_length))
        return rows

    def _fill_paraxial(self) -> List[Tuple[Any, ...]]:
        rows = []
        for w in self._p.wavelengths_um:
            for k, s in enumerate(self._table(w).surfaces, start=1):
                rows.append((k, "marginal", w, s.y, s.u, s.u_prime, s.u + s.c * s.y, s.n, s.n_prime))
                ub_prime = (s.n * s.ubar - s.ybar * s.c * (s.n_prime - s.n)) / s.n_prime
                rows.append((k, "chief", w, s.ybar, s.ubar, ub_prime, s.ubar + s.c * s.ybar, s.n, s.n_prime))
        return rows

    def _fill_aberrations(self) -> List[Tuple[Any, ...]]:
        p = self._p
        w = p.primary_um
        t = self._table(w)
        rows = []
        names = ("S_I", "S_II", "S_III", "S_IV", "S_V", "C_L", "C_T")
        for k, (sph, asp) in enumerate(zip(t.terms, t.aspheric), start=1):
            for part, sums in (("sphere", sph), ("aspheric", asp)):
                for nm in names:
                    rows.append((k, nm, 3, "seidel_sum", part, getattr(sums, nm), "mm", w))
            from ray_tracing_shapely.optical_elements.imaging.structural import SeidelSums  # noqa: PLC0415
            total = SeidelSums(*(getattr(sph, nm) + getattr(asp, nm) for nm in names))
            for nm, val in total.wave_coefficients(w).items():
                if nm == "W220P":
                    continue
                rows.append((k, nm, 3, "wave_coefficient", "total", val, "waves", w))
        try:
            from .lens_buchdahl import THIRD, buchdahl_table  # noqa: PLC0415
            b = buchdahl_table(self.optic)
            for k, r in zip(b.surfaces, b.rows):
                for nm, val in r.items():
                    order = 3 if nm in THIRD else (7 if nm == "SA7" else 5)   # LCOMA, SOBSA, TOBSA are fifth
                    rows.append((int(k), nm, order, "buchdahl", "total", val, "mm", b.wavelength_um))
        except Exception as e:  # noqa: BLE001 -- the third order stands without Buchdahl's; the reason is kept
            self._cache["buchdahl"] = f"{type(e).__name__}: {e}"
        return rows

    def _fill_real_rays(self) -> List[Tuple[Any, ...]]:
        import optiland.backend as be  # noqa: PLC0415
        o, p = self.optic, self._p
        px = np.array([a for a, _ in RAY_PUPIL])
        py = np.array([b for _, b in RAY_PUPIL])
        rows, ray = [], 0
        ns = o.surfaces.num_surfaces
        for fi, (value, hy) in enumerate(zip(p.fields, self._hy())):
            for w in p.wavelengths_um:
                o.trace_generic(be.array(np.zeros_like(px)), be.array(np.full_like(py, hy)), be.array(px),
                                be.array(py), float(w))
                sg = o.surfaces
                cols = [_arr(getattr(sg, a)).reshape(ns, -1) for a in ("x", "y", "z", "L", "M", "N", "intensity")]
                for j in range(len(px)):
                    for k in range(1, ns):
                        x, y, z, L, M, N, inten = (c[k, j] for c in cols)
                        rows.append((ray, fi, value, hy, w, px[j], py[j], k, x, y, z, L, M, N,
                                     int(not (inten > 0.0) or not math.isfinite(x))))
                    ray += 1
        return rows

    def _fill_field_metrics(self) -> List[Tuple[Any, ...]]:
        from ray_tracing_shapely.optical_elements.imaging.evaluation import strehl_from_rms  # noqa: PLC0415

        from .lens_design import rms_spot  # noqa: PLC0415
        from .lens_evaluation import rms_wavefront  # noqa: PLC0415
        from .lens_merit import focal_lines  # noqa: PLC0415
        from .lens_operating import distortion_by_field  # noqa: PLC0415
        o, p = self.optic, self._p
        hys = self._hy()
        dist = {round(d["Hy"], 12): d["percent"] for d in distortion_by_field(o, hys)}
        try:
            from optiland.analysis import RelativeIllumination  # noqa: PLC0415
            ri = RelativeIllumination(o, num_fields=33, num_pupil=32).data
            grid, rel = _arr(ri["Hy"]).ravel(), np.asarray(ri["relative_illumination"][0], dtype=float).ravel()
        except Exception:  # noqa: BLE001 -- the column is left null, the rest stands
            grid = rel = None
        rows = []
        for fi, (value, hy) in enumerate(zip(p.fields, hys)):
            s = t = None
            if hy != 0.0:
                s, t = focal_lines(o, value)
            r = None if grid is None else float(np.interp(abs(hy), grid, rel))
            for w in list(p.wavelengths_um) + [None]:
                spot = rms_spot(o, hy, None if w is None else [w])
                spot_um = None if not math.isfinite(spot) else 1000.0 * spot
                if w is None:
                    rows.append((fi, value, hy, None, spot_um, None, None, dist.get(round(hy, 12)), s, t, r))
                    continue
                rw = rms_wavefront(o, hy, w)
                primary = abs(w - p.primary_um) <= 1e-12
                rows.append((fi, value, hy, w, spot_um, rw, strehl_from_rms(rw), dist.get(round(hy, 12)) if primary
                             else None, s if primary else None, t if primary else None, r if primary else None))
        return rows

    def _fill_mtf(self) -> List[Tuple[Any, ...]]:
        from .imaging import paraxial_summary  # noqa: PLC0415
        from .lens_evaluation import mtf_at  # noqa: PLC0415
        o, p = self.optic, self._p
        w = p.primary_um
        cutoff = 1.0 / (w * 1e-3 * paraxial_summary(o)["fno"])
        freqs = [share * cutoff for share in MTF_SHARES]
        rows = []
        for fi, hy in enumerate(self._hy()):
            m = mtf_at(o, hy, freqs, w)
            for az in ("T", "S"):
                for share, q, v in zip(MTF_SHARES, freqs, m[az]):
                    rows.append((fi, hy, az, q, share, 0.0, v, w))
        return rows

    def _fill_foci(self) -> List[Tuple[Any, ...]]:
        from .lens_colour import best_foci, paraxial_foci, zonal_foci  # noqa: PLC0415
        o, waves = self.optic, list(self._p.wavelengths_um)
        rows = [(w, "paraxial", None, z, None) for w, z in zip(waves, paraxial_foci(o, waves))]
        paraxial = [r[3] for r in rows]
        span = 2.0 + 2.0 * max(abs(z) for z in paraxial)            # the search reaches past every paraxial focus
        rows += [(f.wavelength_um, "best", None, f.shift, 1000.0 * f.rms) for f in best_foci(o, waves, span=span)]
        for w in waves:
            rows += [(w, "zonal", zone, z, None) for zone, z in zip(ZONES, zonal_foci(o, w, ZONES))]
        return rows

    def _fill_stress(self) -> List[Tuple[Any, ...]]:
        from ray_tracing_shapely.optical_elements.imaging.stress import weighted_power  # noqa: PLC0415

        from .lens_stress import n_sin_i  # noqa: PLC0415
        surfaces = self._table(self._p.primary_um).surfaces
        last = surfaces[-1]
        nu = last.n_prime * last.u_prime
        refracting = [k for k, s in enumerate(surfaces, start=1) if s.n != s.n_prime]
        rays = {}
        for key, (hy, py) in (("marginal", (0.0, 1.0)), ("chief", (1.0, 0.0)), ("upper", (1.0, 1.0)),
                              ("lower", (1.0, -1.0))):
            try:
                rays[key] = dict(zip(refracting, n_sin_i(self.optic, hy, py)))
            except ValueError:
                rays[key] = {}
        rows = []
        for k, s in enumerate(surfaces, start=1):
            wp = weighted_power(s)
            rows.append((k, wp, wp / nu if nu else None, *(rays[r].get(k) for r in ("marginal", "chief", "upper",
                                                                                  "lower"))))
        return rows

    def _fill_merit_items(self) -> List[Tuple[Any, ...]]:
        if self.spec is None:
            raise ValueError("the merit function needs the lens's specification: set a lens from the lens blocks")
        from .lens_blocks import Lens, lens_merit  # noqa: PLC0415
        got = lens_merit(Lens(self.spec, self.optic))
        return [(name, c["merit"], c["weight"], c["share"]) for name, c in got["categories"].items()]

    def _fill_tolerances(self) -> List[Tuple[Any, ...]]:
        from .lens_tolerance import sensitivity  # noqa: PLC0415
        got = sensitivity(self.optic, dict(TOLERANCE_LIMITS), wavelengths_um=[self._p.primary_um], **TOLERANCE_OPTIONS)
        rows = []
        for r in got["rows"]:
            key = next((k for k in TOLERANCE_LIMITS if k.split("_")[0] in r["label"].lower()), None)
            rows.append((r["label"], key, r["minus"], r["plus"], r["change_minus"], r["change_plus"], got["nominal"]))
        return rows

    def _fill_ghosts(self) -> List[Tuple[Any, ...]]:
        from .lens_ghosts import first_order_table  # noqa: PLC0415
        return [(int(a), int(b), g["ghost_mm"], g["pupil_mm"], g["f_number"], g["blur_mm"])
                for (a, b), g in first_order_table(self.optic).items()]

    def _fill_configurations(self) -> List[Tuple[Any, ...]]:
        return [(k, pos.label, int(s), t) for k, pos in enumerate(self._p.positions) for s, t in pos.spaces]


# --- the "why" questions SQL cannot answer -----------------------------------------------------------------------

def stop_shift(db: LensDatabase, to_surface: int) -> Dict[str, Any]:
    """The Seidel sums with the stop moved to ``to_surface`` (from 1), by the closed form (Table A1.4): the sums now,
    S̄ = −ȳ/y there, and the sums after (`eccentricity.stop_shift_to`, `SeidelSums.stop_shifted`)."""
    from ray_tracing_shapely.optical_elements.imaging.eccentricity import stop_shift_to  # noqa: PLC0415
    t = db._table(db.prescription.primary_um)
    if not 1 <= to_surface <= len(t.surfaces):
        raise ValueError(f"the stop can move to a surface 1..{len(t.surfaces)}, got {to_surface}")
    s_bar = stop_shift_to(t.surfaces, to_surface - 1)
    after = t.sums.stop_shifted(s_bar)
    names = ("S_I", "S_II", "S_III", "S_IV", "S_V", "C_L", "C_T")
    return {"from_surface": db.prescription.stop, "to_surface": to_surface, "stop_shift": s_bar,
            "before": {n: getattr(t.sums, n) for n in names}, "after": {n: getattr(after, n) for n in names},
            "unit": "mm, book sign", "wavelength_um": db.prescription.primary_um}


def sensitivity_of_sums(db: LensDatabase, variables: str = "curvatures") -> Dict[str, Any]:
    """∂(Seidel sum)/∂(variable) for each surface's curvature, or each gap's thickness, by the core's forward
    differences (`least_squares.jacobian`) on `seidel_table_of`: which surface moves which aberration most."""
    from dataclasses import replace  # noqa: PLC0415

    from ray_tracing_shapely.optical_elements.imaging.least_squares import jacobian  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.imaging.seidel_tables import seidel_table_of  # noqa: PLC0415
    if variables not in ("curvatures", "thicknesses"):
        raise ValueError("variables is curvatures or thicknesses")
    p, w = db.prescription, db.prescription.primary_um
    indices = db._indices(w)
    names = ("S_I", "S_II", "S_III", "S_IV", "S_V")
    k = len(p.surfaces)
    which = list(range(k)) if variables == "curvatures" else list(range(k - 1))

    def sums(x: np.ndarray) -> List[float]:
        surfaces = list(p.surfaces)
        for j, v in zip(which, x):
            s = surfaces[j]
            if variables == "curvatures":
                surfaces[j] = replace(s, radius=math.inf if v == 0.0 else 1.0 / v)
            else:
                surfaces[j] = replace(s, thickness=float(v))
        t = seidel_table_of(replace(p, surfaces=tuple(surfaces), positions=()), indices=indices)
        return [getattr(t.sums, n) for n in names]

    x0 = np.array([p.surfaces[j].curvature if variables == "curvatures" else p.surfaces[j].thickness for j in which])
    steps = np.array([1e-6 if variables == "curvatures" else 1e-4 for _ in which])
    J = jacobian(sums, x0, steps)
    return {"variables": [f"{'c' if variables == 'curvatures' else 't'}{j + 1}" for j in which], "terms": list(names),
            "jacobian": [[float(v) for v in row] for row in J],
            "unit": "mm per (1/mm)" if variables == "curvatures" else "mm per mm", "wavelength_um": w}


def limit(db: LensDatabase) -> Dict[str, Any]:
    """What dominates the lens's error on axis and at the full field: third order, fifth order or colour, each as a
    transverse size in mm at full pupil, beside the real RMS spot (`lens_design.rms_spot`).

    - third order: the Seidel sums as transverse aberrations (`lens_forms.transverse_aberrations`), on axis the
      spherical aberration alone;
    - fifth order: Buchdahl's totals as transverse aberrations (`lens_buchdahl.transverse`), on axis SA5 and SA7;
    - colour: axial colour, and at the full field lateral colour too (`transverse_aberrations`).

    The largest sum of sizes names the limit. Between the axis and the full field the terms grow by different powers
    of the field, which is why only these two are judged.
    """
    from ray_tracing_shapely.optical_elements.imaging.lens_forms import transverse_aberrations  # noqa: PLC0415

    from .lens_buchdahl import buchdahl_table, transverse  # noqa: PLC0415
    from .lens_design import rms_spot  # noqa: PLC0415
    p = db.prescription
    t = db._table(p.primary_um)
    last = t.surfaces[-1]
    third = transverse_aberrations(t.sums, n_prime=last.n_prime, u_prime=last.u_prime, invariant=t.invariant)
    why = None
    try:
        b = buchdahl_table(db.optic)
        fifth = {k: v for k, v in transverse(b.totals, b.mu).items() if k.endswith("5") or k in ("LCOMA", "SOBSA",
                                                                                                  "TOBSA", "SA7")}
    except Exception as e:  # noqa: BLE001 -- the fifth order is left out, with the reason
        fifth, why = {}, f"{type(e).__name__}: {e}"
    rows = []
    for hy, place in ((0.0, "axis"), (1.0, "full field")):
        if hy == 0.0:
            t3 = {"spherical": third["spherical"]}
            t5 = {k: fifth[k] for k in ("SA5", "SA7") if k in fifth}
            col = {"axial_colour": third["axial_colour"]}
        else:
            t3 = {k: third[k] for k in ("spherical", "coma", "tangential", "sagittal", "distortion")}
            t5 = dict(fifth)
            col = {"axial_colour": third["axial_colour"], "lateral_colour": third["lateral_colour"]}
        parts = {"third_order": sum(abs(v) for v in t3.values()),
                 "fifth_order": sum(abs(v) for v in t5.values()) if t5 else None,
                 "colour": sum(abs(v) for v in col.values())}
        known = {k: v for k, v in parts.items() if v is not None}
        spot = rms_spot(db.optic, hy)
        rows.append({"place": place, "hy": hy, **parts, "third_order_terms": t3, "fifth_order_terms": t5,
                     "colour_terms": col, "rms_spot_mm": spot if math.isfinite(spot) else None,
                     "limit": max(known, key=known.get)})
    out: Dict[str, Any] = {"fields": rows, "unit": "mm, transverse at full pupil", "wavelength_um": p.primary_um}
    if why:
        out["fifth_order_unavailable"] = why
    return out


__all__ = ["LensDatabase", "MTF_SHARES", "RAY_PUPIL", "TABLES", "TOLERANCE_LIMITS", "TOLERANCE_OPTIONS", "Table", "ZONES", "limit",
           "sensitivity_of_sums", "stop_shift"]
