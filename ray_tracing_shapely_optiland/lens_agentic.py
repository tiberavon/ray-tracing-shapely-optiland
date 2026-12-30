"""
Python-specific module: lens_agentic -- read-only tools over imaging lenses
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
What an assistant can ask of the lenses a session designed
===============================================================================
Lenses are put in view by name, after they are made:

    from ray_tracing_shapely_optiland import agentic, lens_agentic
    agentic.register()                          # once: the 3D tools and these
    lens_agentic.set_lens_context(lens)         # a `lens_blocks.Lens`, by its name
    lens_agentic.set_lens_context(lens2, name="rear stop")

The tools read and never change: which lenses there are; one lens's
specification, prescription and numbers (first order, wave coefficients, spot,
distortion, and the steps that made it); its wave coefficients surface by
surface; the Zernike terms each surface adds to the real wavefront; how
its 2D section traces against Optiland; its merit function by
the categories of Sasián's eq. 11.2; and whether its field sampling is enough
(the RMS spot over equal-area field points, more points until it settles).

Beside these summaries, each lens has a database (`lens_db`): thirteen tables
filled on demand from its record, read by SQL (`describe_lens_schema`,
`query_lens`), and three questions SQL cannot answer: the sums after a stop
shift (`lens_stop_shift`), how each sum moves with each curvature or gap
(`lens_sensitivity`), and what limits the lens (`lens_limit`).

What a sequential trace cannot see (ghost paths, the rim or stop that stops a
ray, light that meets the barrel, total internal reflection) is asked of the
lens's section run by the 2D simulator: `trace_lens_section` puts that run in
a context of its own, named after the lens, whose tables map each face to the
lens's surface; the core's 2D tools read it once it is made active
(``set_active_context``). It is the one tool here that adds something: a
context, never a change to a lens. Each answers with
``{"status": "ok"|"error", ...}`` and never raises (``C-AGENT-01``). They live in the
core's context registry under ``optiland.lenses`` (``set_extension_context``),
so the core's ``clear_context`` clears them too.
===============================================================================
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ray_tracing_shapely.analysis.agentic_tools import get_extension_context, set_extension_context

LENS_KEY = "optiland.lenses"
_MISSING = ("No lens set. Call ray_tracing_shapely_optiland.lens_agentic.set_lens_context(lens) with a lens from "
            "the lens blocks (two_doublet_lens, optimise_lens, generated_lens).")


def _ok(data: Any) -> Dict[str, Any]:
    return {"status": "ok", "data": data}


def _error(message: str) -> Dict[str, str]:
    return {"status": "error", "message": message}


def _in(context_name: Optional[str]) -> Dict[str, Any]:
    return {} if context_name is None else {"context_name": context_name}


def set_lens_context(lens: Any, *, name: Optional[str] = None, context_name: Optional[str] = None) -> str:
    """Put a lens in view of the lens tools, beside those already there.

    Args:
        lens: A `lens_blocks.Lens`.
        name: What the tools call it; its specification's name by default. The same name again replaces it.
        context_name: The core's context to put it in; the active one by default.

    Returns:
        The name it is known by.
    """
    try:
        held = dict(get_extension_context(LENS_KEY, _MISSING))
    except RuntimeError:
        held = {}
    key = name or lens.spec.name
    held[key] = lens
    set_extension_context(LENS_KEY, held, **_in(context_name))
    return key


def _lens(name: Optional[str]) -> Any:
    held = get_extension_context(LENS_KEY, _MISSING)
    if name is None:
        if len(held) != 1:
            raise RuntimeError(f"{len(held)} lenses are set: name one of {sorted(held)}")
        return next(iter(held.values()))
    if name not in held:
        raise RuntimeError(f"no lens {name!r}; lenses: {sorted(held)}")
    return held[name]


def list_lenses() -> Dict[str, Any]:
    """The lenses set, each with its specification and the steps that made it.

    Returns:
        ``{"status": "ok", "data": [{"name", "focal_length", "f_number", "half_field_deg", "total_track", "steps"}]}``.
    """
    try:
        held = get_extension_context(LENS_KEY, _MISSING)
    except RuntimeError as e:
        return _error(str(e))
    return _ok([{"name": k, "focal_length": v.spec.focal_length, "f_number": v.spec.f_number,
                 "half_field_deg": v.spec.half_field_deg, "total_track": v.spec.total_track,
                 "steps": [s["step"] for s in v.steps]} for k, v in held.items()])


def describe_lens(name: Optional[str] = None) -> Dict[str, Any]:
    """One lens: its specification, its construction's numbers, its listing and its record (``prescription``,
    `P-LENS-PRESCRIPTION`'s JSON form) and what it does now (first-order
    data, wave coefficients in waves, RMS spot in µm at 0, 0.7 and 1 of the field, distortion in %), and each step's
    spot.

    Args:
        name: The lens; may be left out when one is set.
    """
    from .lens_blocks import lens_metrics  # noqa: PLC0415
    from .starting_points import spec_to_dict  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    try:
        out = lens_metrics(lens)
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")
    return _ok({"specification": spec_to_dict(lens.spec), "construction": lens.construction, **out,
                "prescription": out["prescription"].to_dict()})


#: The sign of `lens_aberrations`' coefficients, said in its answer.
WAVE_SIGN_NOTE = ("book sign: a positive thin lens has positive W040. Optiland's own seidels() has the opposite sign: "
                  "do not mix the two")


def lens_aberrations(name: Optional[str] = None) -> Dict[str, Any]:
    """One lens's primary aberrations surface by surface: W040, W131, W222, W220, W311 and W220P in waves at the
    primary wavelength (the book's sign), each surface's share and the sum, with the unit, the wavelength, the sign
    and what each term is.

    Args:
        name: The lens; may be left out when one is set.
    """
    from .imaging import (WAVE_TERM_MEANINGS, petzval_waves, wave_coefficients,  # noqa: PLC0415
                          wave_coefficients_per_surface)
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    try:
        per_surface, total = wave_coefficients_per_surface(lens.optic), wave_coefficients(lens.optic)
        petzval = petzval_waves(lens.optic)
        per_surface["W220P"], total["W220P"] = petzval["per_surface"], petzval["sum"]
        return _ok({"per_surface": per_surface, "sum": total, "unit": "waves",
                    "wavelength_um": float(lens.optic.primary_wavelength), "sign": WAVE_SIGN_NOTE,
                    "terms": dict(WAVE_TERM_MEANINGS)})
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")


def lens_wavefront_by_surface(field_hy: float = 1.0, name: Optional[str] = None) -> Dict[str, Any]:
    """One lens's real wavefront surface by surface at one field: the Zernike terms each surface adds (focus,
    astigmatism, coma, trefoil, spherical and the secondary astigmatism, coma and spherical), in waves RMS (Noll) at
    the primary wavelength, from real rays; the image shift and the whole lens (Optiland's ZernikeOPD); beside them,
    each surface's Seidel terms put in the same RMS terms; with the unit, the wavelength, the sign and each term's
    (n, m). Not comparable with lens_aberrations' W040, W131... directly: those are heights at the edge of the pupil.

    Args:
        field_hy: The field, as a fraction of the largest (the angle over the largest angle); 1 by default.
        name: The lens; may be left out when one is set.
    """
    from .imaging import wave_coefficients_per_surface  # noqa: PLC0415
    from .lens_wavefront import paraxial_field, seidel_as_zernike, wavefront_by_surface  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    try:
        result = wavefront_by_surface(lens.optic, float(field_hy))
        out = result.summary()
        W = wave_coefficients_per_surface(lens.optic)
        H = paraxial_field(lens.optic, float(field_hy)) if field_hy else 0.0
        out["seidel_per_surface"] = {
            str(s): {k: round(v, 4) for k, v in seidel_as_zernike({t: W[t][i] for t in W}, H).items() if k != "tilt"}
            for i, s in enumerate(result.surface_numbers)}
        out["seidel_note"] = ("each surface's Seidel terms (third order, what the surface does alone) in the same "
                              "waves RMS; the real terms also hold the higher orders and what a surface induces "
                              "from the aberration reaching it")
        return _ok(out)
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")


def lens_section_check(name: Optional[str] = None, wavelength_nm: Optional[float] = None) -> Dict[str, Any]:
    """How one lens's 2D section traces against Optiland: the same meridional rays (three fields, five pupil
    heights), their heights on the image plane, the worst difference, the stated tolerance, and the faces laid flat.

    Args:
        name: The lens; may be left out when one is set.
        wavelength_nm: The wavelength; the primary by default.
    """
    from .lens_section import compare_section  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    try:
        return _ok(compare_section(lens.optic, wavelength_um=None if wavelength_nm is None else wavelength_nm / 1000.0))
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")


def trace_lens_section(name: Optional[str] = None, overfill: float = 1.0, ray_density: float = 1.0) -> Dict[str, Any]:
    """Run one lens's 2D section by the simulator, in a barrel, into an agent context named after it ("<name> (2D)",
    `lens_section.traced_section`): every split kept, each face mapped to the lens's surface (``surface_map``,
    ``surface_hits``, ``image_paths`` beside the 2D tables). The active context is left as it is; make the new one
    active to read it with ``describe_schema`` and ``query_rays``.

    Args:
        name: The lens; may be left out when one is set.
        overfill: Each beam's width over the lens's own pupil (1.3: 30 % wider), so the rims and stop stop light.
        ray_density: Rays per mm of each beam, about.
    """
    from .lens_section import traced_section  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    label = name or lens.spec.name
    try:
        run = traced_section(lens.optic, overfill=float(overfill), ray_density=float(ray_density),
                             context_name=f"{label} (2D)")
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")
    run.pop("faces")
    return _ok(run)


def lens_merit(name: Optional[str] = None, distortion_weight: float = 0.0) -> Dict[str, Any]:
    """One lens's merit function (`lens_design.merit_by_categories`): the whole (eq. 11.1) and each category's
    (eq. 11.2: image quality, packaging, distortion, first order), with their weights and shares of the whole.

    Args:
        name: The lens; may be left out when one is set.
        distortion_weight: the weight of Seidel distortion, 0 to leave it out.
    """
    from .lens_design import merit_by_categories  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))
    try:
        got = merit_by_categories(lens.optic, lens.spec, distortion_weight=float(distortion_weight))
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")
    return _ok({"merit": got["merit"], "categories": got["categories"]})


def lens_sampling(name: Optional[str] = None, rel_tol: float = 0.02) -> Dict[str, Any]:
    """Whether one lens's field sampling is enough (§11.1): its polychromatic RMS spot averaged over the field's
    area at 3, 5, 9 and 17 equal-area field points, until it changes by less than ``rel_tol``.

    Args:
        name: The lens; may be left out when one is set.
        rel_tol: the relative change taken as no meaningful change.
    """
    from ray_tracing_shapely.optical_elements.imaging.sampling import (area_weights, equal_area_fields,  # noqa: PLC0415
                                                                       sample_until_converged)

    from .lens_design import rms_spot  # noqa: PLC0415
    try:
        lens = _lens(name)
    except RuntimeError as e:
        return _error(str(e))

    def mean_spot_um(n: int) -> float:
        h = equal_area_fields(n)
        return 1000.0 * sum(w * rms_spot(lens.optic, x) for x, w in zip(h, area_weights(h)))

    try:
        c = sample_until_converged(mean_spot_um, [3, 5, 9, 17], rel_tol=float(rel_tol))
    except Exception as e:  # noqa: BLE001 -- C-AGENT-01
        return _error(f"{type(e).__name__}: {e}")
    return _ok({"field_points": list(c.samplings), "mean_rms_spot_um": list(c.values), "settled_at": c.settled_at,
                "rel_tol": c.rel_tol})


# --- the lens database (P-LENS-DATABASE) ---------------------------------------------------------------------

def database_of(lens: Any, name: Optional[str] = None) -> Any:
    """The lens's `lens_db.LensDatabase`, made on first use and kept with the lens (its tables fill as asked)."""
    from .lens_db import LensDatabase  # noqa: PLC0415
    db = lens.__dict__.get("_database")
    if db is None:
        db = LensDatabase(lens.prescription, lens.spec, name=name or lens.spec.name)
        lens.__dict__["_database"] = db
    return db


def _db(name: Optional[str]) -> Any:
    return database_of(_lens(name), name)


def describe_lens_schema(name: Optional[str] = None) -> Dict[str, Any]:
    """The lens database's thirteen tables: what a row is, each column's meaning, what fills the table, whether it
    is slow, and whether it is filled yet (a table fills the first time a query names it).

    Args:
        name: The lens; may be left out when one is set.
    """
    try:
        return _ok(_db(name).describe())
    except RuntimeError as e:
        return _error(str(e))
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")


def query_lens(sql: str, name: Optional[str] = None) -> Dict[str, Any]:
    """Run a read-only SQL SELECT against one lens's database (describe_lens_schema for the tables). The tables it
    names are filled first; a table that cannot be filled for this lens is reported under ``unfilled``. Results are
    capped at 200 rows: aggregate or use LIMIT. In HAVING, repeat the aggregate rather than its alias.

    Args:
        sql: A SQL SELECT query string.
        name: The lens; may be left out when one is set.
    """
    import sqlite3  # noqa: PLC0415
    try:
        return _ok(_db(name).query(sql))
    except (ValueError, RuntimeError) as e:
        return _error(str(e))
    except sqlite3.OperationalError as e:
        return _error(f"SQL error: {e}")
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")


def lens_stop_shift(to_surface: int, name: Optional[str] = None) -> Dict[str, Any]:
    """One lens's Seidel sums with the stop moved to another surface, by the closed form (`lens_db.stop_shift`).

    Args:
        to_surface: The surface the stop moves to, from 1.
        name: The lens; may be left out when one is set.
    """
    from .lens_db import stop_shift  # noqa: PLC0415
    try:
        return _ok(stop_shift(_db(name), int(to_surface)))
    except (ValueError, RuntimeError) as e:
        return _error(str(e))
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")


def lens_sensitivity(variables: str = "curvatures", name: Optional[str] = None) -> Dict[str, Any]:
    """How each Seidel sum moves with each surface's curvature or each gap's thickness (`lens_db.sensitivity_of_sums`).

    Args:
        variables: ``curvatures`` or ``thicknesses``.
        name: The lens; may be left out when one is set.
    """
    from .lens_db import sensitivity_of_sums  # noqa: PLC0415
    try:
        return _ok(sensitivity_of_sums(_db(name), variables))
    except (ValueError, RuntimeError) as e:
        return _error(str(e))
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")


def lens_limit(name: Optional[str] = None) -> Dict[str, Any]:
    """What limits one lens on axis and at the full field: third order, fifth order or colour (`lens_db.limit`).

    Args:
        name: The lens; may be left out when one is set.
    """
    from .lens_db import limit  # noqa: PLC0415
    try:
        return _ok(limit(_db(name)))
    except (ValueError, RuntimeError) as e:
        return _error(str(e))
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")


_NAME = {"name": {"type": "string", "description": "The lens's name, as list_lenses gives it; may be left out when "
                                                   "one lens is set."}}

TOOLS = [
    (list_lenses, "List the imaging lenses set in the extension context: each one's name, focal length, F-number, half field, "
                  "total track, and the steps that made it (construction, re-solve, optimisation). Start here for "
                  "lens questions.", {"type": "object", "properties": {}, "required": []}),
    (describe_lens, "Describe one imaging lens: its specification, its construction's numbers, its prescription "
                    "(radius, thickness, medium, stop per surface) and what it does now: first-order data, wave "
                    "coefficients (waves), RMS spot (µm) at 0, 0.7 and 1 of the field, distortion (%), each step's spot.",
     {"type": "object", "properties": dict(_NAME), "required": []}),
    (lens_aberrations, "One imaging lens's primary aberrations surface by surface: the wave coefficients W040, W131, "
                       "W222, W220, W311 and W220P (the Petzval part, already inside W220) in waves at the primary "
                       "wavelength, each surface's share and their sum; the answer carries its unit, wavelength, "
                       "sign (the book's, opposite to Optiland's seidels()) and what each term is.",
     {"type": "object", "properties": dict(_NAME), "required": []}),
    (lens_wavefront_by_surface, "One imaging lens's real wavefront surface by surface at one field: the Zernike "
                                "terms (Noll, waves RMS at the primary wavelength) each surface adds, from real rays: "
                                "focus, astigmatism, coma, trefoil, spherical and their secondary terms; the image "
                                "shift, the whole lens and its RMS; each surface's Seidel terms in the same units "
                                "beside them. Where the Seidel terms stop being enough. Not the W040, W131... of "
                                "lens_aberrations (heights at the pupil's edge).",
     {"type": "object", "properties": {"field_hy": {"type": "number", "description": "The field as a fraction of "
                                                    "the largest, 0 to 1; 1 by default."}, **_NAME},
      "required": []}),
    (lens_section_check, "How one imaging lens's section in the 2D scene traces against Optiland's sequential trace: "
                         "the same meridional rays' heights on the image plane, the worst difference in mm, the "
                         "stated tolerance, and the faces laid flat in 2D.",
     {"type": "object", "properties": {**_NAME, "wavelength_nm": {"type": "number", "description":
                                                                  "The wavelength in nm; the primary by default."}},
      "required": []}),
    (trace_lens_section, "Run one imaging lens's 2D section by the 2D simulator, in a barrel, into a context of its "
                         "own named '<lens> (2D)', each face mapped to the lens's surface (tables surface_map, "
                         "surface_hits, image_paths): for what a sequential trace cannot see, ghost paths, the rim or "
                         "stop that stops a ray, light that meets the barrel, total internal reflection. Make the "
                         "context active, then query_rays. Meridional rays only: nothing sagittal.",
     {"type": "object", "properties": {**_NAME,
                                       "overfill": {"type": "number", "description":
                                                    "Each beam's width over the lens's pupil; 1 by default, 1.3 to "
                                                    "light the rims and the stop."},
                                       "ray_density": {"type": "number", "description":
                                                       "Rays per mm of each beam; 1 by default."}},
      "required": []}),
    (lens_merit, "One imaging lens's merit function, as the optimiser sees it: the whole (Sasián eq. 11.1) and each "
                 "category's (eq. 11.2: image quality from the RMS spots, packaging from the edges, distortion, first "
                 "order from the focal length and track), with weights and each category's share.",
     {"type": "object", "properties": {**_NAME, "distortion_weight": {"type": "number", "description":
                                                                      "Seidel distortion's weight; 0 leaves it out."}},
      "required": []}),
    (describe_lens_schema, "Describe one imaging lens's database for query_lens: thirteen tables (lens, surfaces, "
                           "paraxial, aberrations, real_rays, field_metrics, mtf, foci, stress, merit_items, tolerances, "
                           "ghosts, configurations), each column's meaning and unit, what fills each table, and whether "
                           "it is filled yet. Start here before writing SQL about a lens.",
     {"type": "object", "properties": dict(_NAME), "required": []}),
    (query_lens, "Run a read-only SQL SELECT against one imaging lens's database (describe_lens_schema first): per "
                 "surface, per field and wavelength, per ray. The tables named are filled on first use (tolerances "
                 "and field_metrics take seconds). Results capped at 200 rows: aggregate or use LIMIT.",
     {"type": "object", "properties": {"sql": {"type": "string", "description": "A SQL SELECT query."}, **_NAME},
      "required": ["sql"]}),
    (lens_stop_shift, "One imaging lens's Seidel sums if the stop moved to another surface, by the closed form "
                      "(Table A1.4): before, after and the stop shift.",
     {"type": "object", "properties": {"to_surface": {"type": "integer", "description": "The surface the stop moves "
                                                      "to, from 1."}, **_NAME}, "required": ["to_surface"]}),
    (lens_sensitivity, "How each Seidel sum of one imaging lens moves with each surface's curvature or each gap's "
                       "thickness: the Jacobian, to see which surface to change for which aberration.",
     {"type": "object", "properties": {"variables": {"type": "string", "enum": ["curvatures", "thicknesses"],
                                                     "description": "What is varied."}, **_NAME}, "required": []}),
    (lens_limit, "What limits one imaging lens on axis and at the full field: third order, fifth order or colour, "
                 "each as a transverse size at full pupil, beside the real RMS spot.",
     {"type": "object", "properties": dict(_NAME), "required": []}),
    (lens_sampling, "Whether one imaging lens's field sampling is enough: its RMS spot (µm) averaged over the field's "
                    "area at 3, 5, 9 and 17 equal-area field points, and where it stopped changing.",
     {"type": "object", "properties": {**_NAME, "rel_tol": {"type": "number", "description":
                                                            "The relative change taken as none; 0.02 by default."}},
      "required": []}),
]

__all__ = ["LENS_KEY", "TOOLS", "database_of", "describe_lens", "describe_lens_schema", "lens_aberrations", "WAVE_SIGN_NOTE", "lens_limit",
           "lens_merit", "lens_sampling", "lens_section_check", "lens_sensitivity", "lens_stop_shift",
           "lens_wavefront_by_surface", "list_lenses",
           "query_lens", "set_lens_context", "trace_lens_section"]
