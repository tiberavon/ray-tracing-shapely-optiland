"""
Python-specific module: lens collection -- the published designs built, opened in Optiland and checked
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
The lens collection, built on this machine and checked in Optiland
===============================================================================
The core's `collection` converts os-optics-lens's records into lens records
(`CollectionEntry`), without Optiland. This module does what needs Optiland:
it opens each entry's lens (`optic_of`) and computes its paraxial focal length
at the lens's primary wavelength, against the one the record states.

    pip install "ray-tracing-shapely-optiland[collection]"   # os-optics-lens, pinned
    python -m ray_tracing_shapely_optiland.lens_collection build

`build` writes the collection into the cache folder
(`collection.default_collection_dir`) and checks it. Each entry's ``checks``:

- ``opened``: the lens became an Optiland ``Optic``;
- ``efl_mm``: Optiland's paraxial focal length at the primary wavelength;
- ``efl_rel_diff``: |efl − stated| / |stated|, None where the record states no
  focal length;
- ``within_1pct``: the converted lens agrees with the record to 1%. An entry
  outside is kept, marked, and left out of a default search.

**What the check shows.** That the conversion reproduces upstream's own
numbers: both come from the same transcription. It cannot show that the
transcription matches the patent.

**The data is not this project's.** Nothing of it ships with this package;
each entry cites its source, and the copied licence and notice files sit in
the collection's folder.
===============================================================================
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import JSON, LENS_PRESCRIPTION, TEXT, BlockTypeError
from ray_tracing_shapely.optical_elements.imaging.collection import (CollectionEntry, build_collection, build_index,
                                                                     default_collection_dir, describe_index, entry,
                                                                     in_default_search, installed_version, open_index)
from ray_tracing_shapely.optical_elements.imaging.collection_reference import confirmation_of, confirmation_text

from .lens_blocks import LENS, Lens

#: The relative difference in focal length an entry may have and stay in a default search.
EFL_TOLERANCE = 0.01


def check_entry(entry: CollectionEntry) -> Dict[str, Any]:
    """Open an entry's lens in Optiland and compare its paraxial focal length with the stated one."""
    from .lens_prescription import optic_of  # noqa: PLC0415
    try:
        optic = optic_of(entry.lens)
        efl = float(optic.paraxial.f2())
    except Exception as exc:  # noqa: BLE001 -- a lens that does not open is a check result, not a crash
        return {"opened": False, "error": f"{type(exc).__name__}: {exc}"[:300], "within_1pct": False}
    stated = entry.stated.get("efl_mm")
    if not math.isfinite(efl):
        return {"opened": True, "efl_mm": None, "efl_rel_diff": None, "within_1pct": False,
                "error": "no finite focal length"}
    if not stated:
        return {"opened": True, "efl_mm": efl, "efl_rel_diff": None, "within_1pct": False,
                "error": "the record states no focal length"}
    rel = abs(efl - float(stated)) / abs(float(stated))
    return {"opened": True, "efl_mm": efl, "efl_rel_diff": rel, "within_1pct": rel <= EFL_TOLERANCE}


def check_collection(path: Optional[Path] = None, *, progress: bool = False) -> Dict[str, Any]:
    """Check every entry of a built collection, write the checks into it, and return the updated manifest."""
    path = Path(path) if path is not None else default_collection_dir()
    lines = (path / "designs.jsonl").read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    within = opened = 0
    t0 = time.perf_counter()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        entry = CollectionEntry.from_dict(json.loads(line))
        checks = check_entry(entry)
        opened += bool(checks["opened"])
        within += bool(checks["within_1pct"])
        out.append(json.dumps(entry.with_checks(checks).to_dict(), ensure_ascii=False))
        if progress and (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(lines)} checked", file=sys.stderr, flush=True)
    (path / "designs.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    from importlib import metadata  # noqa: PLC0415
    manifest.update({"checked": True, "opened": opened, "within_1pct": within, "efl_tolerance": EFL_TOLERANCE,
                     "optiland": metadata.version("optiland"),
                     "check_seconds": round(time.perf_counter() - t0, 1)})
    (path / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    build_index(path)
    return manifest


def build(out: Optional[Path] = None, *, check: bool = True, allow_other_version: bool = False,
          progress: bool = False) -> Dict[str, Any]:
    """Build the collection from the installed os-optics-lens into ``out`` (the cache folder by default), check it
    in Optiland unless ``check`` is False, and return the manifest."""
    version = installed_version()
    if out is None:
        out = default_collection_dir(version or "unknown")
    t0 = time.perf_counter()
    manifest = build_collection(out=out, allow_other_version=allow_other_version)
    manifest["convert_seconds"] = round(time.perf_counter() - t0, 1)
    (Path(out) / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if check:
        return check_collection(out, progress=progress)
    build_index(out)
    return manifest


# --- stock lenses ------------------------------------------------------------------------------------------------

#: How close a stock part's focal length must come to the one optoparts traced from the same prescription.
STOCK_TRACE_TOLERANCE = 1e-3


def check_stock(path: Optional[Path] = None, *, tolerance: float = STOCK_TRACE_TOLERANCE) -> Dict[str, Any]:
    """Compute each stock part's paraxial focal length from its glasses at its design wavelength (Optiland's data,
    `lens_stock.index_of`), write the checks, and list again only the parts whose focal length is optoparts' own
    trace of the same prescription within ``tolerance`` (the conversion kept the part). The vendor's printed focal
    length, often rounded (a lens sold as f = 4 mm traces to 3.95), is compared too: ``within_1pct``.
    Returns the manifest."""
    from ray_tracing_shapely.optical_elements.imaging.stock import load_stock_list  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.imaging.stock_sources import (default_stock_dir,  # noqa: PLC0415
                                                                            load_stock_parts, write_checked)

    from .lens_stock import index_of  # noqa: PLC0415
    path = Path(path) if path is not None else default_stock_dir()
    details = load_stock_parts(path)
    by_wave: Dict[float, Any] = {}
    t0 = time.perf_counter()
    for d in details:
        part = next(iter(load_stock_list({"parts": [d["part"]]})))
        w = float(d.get("design_wavelength_nm") or 587.6) / 1000.0
        n_of = by_wave.setdefault(w, index_of(w))
        try:
            f = part.focal_length_at([n_of(g) for g in part.glasses])
        except Exception as exc:  # noqa: BLE001 -- a glass Optiland cannot read is a check result
            d["checks"] = {"efl_mm": None, "within_1pct": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
            continue
        vendor = d.get("vendor_efl_mm")
        traced = ((d.get("optoparts_checks") or {}).get("prescription") or {}).get("efl_traced_mm")
        rel = None if not vendor else abs(f - float(vendor)) / abs(float(vendor))
        vs_trace = None if not traced else abs(f - float(traced)) / abs(float(traced))
        d["checks"] = {"efl_mm": f, "wavelength_um": w, "efl_rel_diff": rel,
                       "within_1pct": rel is not None and rel <= EFL_TOLERANCE, "trace_rel_diff": vs_trace,
                       "trace_agrees": vs_trace is not None and vs_trace <= tolerance}
    from importlib import metadata  # noqa: PLC0415
    within = sum(1 for d in details if d["checks"].get("within_1pct"))
    agrees = sum(1 for d in details if d["checks"].get("trace_agrees"))
    return write_checked(path, details, lambda d: bool(d["checks"].get("trace_agrees")),
                         {"trace_agrees": agrees, "trace_tolerance": tolerance, "within_1pct": within,
                          "efl_tolerance": EFL_TOLERANCE, "optiland": metadata.version("optiland"),
                          "check_seconds": round(time.perf_counter() - t0, 1)})


def build_stock_list(out: Optional[Path] = None, *, source: Optional[Path] = None, check: bool = True,
                     progress: bool = False) -> Dict[str, Any]:
    """Fetch optoparts at the pinned commit (or read a checkout, ``source``), build the stock list into ``out``
    (the cache folder by default), each lens once, check it, and return the manifest. Show
    `stock_sources.OPTOPARTS_TERMS` before calling it: the command line does."""
    from ray_tracing_shapely.optical_elements.imaging.stock_sources import (OPTOPARTS_COMMIT,  # noqa: PLC0415
                                                                            build_stock, default_stock_dir,
                                                                            download_optoparts)
    out = Path(out) if out is not None else default_stock_dir()
    t0 = time.perf_counter()
    if source is None:
        say = (lambda m: print(m, file=sys.stderr, flush=True)) if progress else None
        root = download_optoparts(out, progress=say)
        commit = OPTOPARTS_COMMIT
    else:
        root, commit = Path(source), None
    manifest = build_stock(root, out, commit=commit)
    manifest["build_seconds"] = round(time.perf_counter() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return check_stock(out) if check else manifest


# --- an entry opened as a lens -----------------------------------------------------------------------------------

#: Said with every design opened: a published design is studied here, not licensed.
PATENT_NOTE = ("A published design, cited for study and simulation. A patent still in force may need a licence to "
               "make or sell the lens; the citation names the patent where the source gives it.")


def specification_of_entry(e: CollectionEntry, optic: Any, name: str = "") -> Any:
    """A specification for an entry's lens: the focal length and F-number Optiland computes for it (at the primary
    wavelength, the F-number from the entrance pupil), the largest field angle (the record's, or the stated half
    field for a lens whose field is a height), its wavelengths and its stated total track."""
    from .lens_design import Specification  # noqa: PLC0415
    lens = e.lens
    f = float(optic.paraxial.f2())
    epd = float(optic.paraxial.EPD())
    half = (max(abs(a) for a in lens.field_angles_deg) if lens.field_angles_deg
            else float(e.stated.get("half_field_deg") or 0.0))
    return Specification(name or e.id, f, abs(f) / epd, half, tuple(lens.wavelengths_um), float(lens.primary_um),
                         total_track=e.stated.get("total_track_mm"))


def open_entry(entry_id: str, name: str = "", path: Optional[Path] = None) -> Tuple[Lens, CollectionEntry]:
    """An entry of the built collection as a `lens_blocks.Lens`, its citation kept with it (``construction``, and so
    on its ``prescription``).

    Raises:
        KeyError: no such entry; FileNotFoundError: no collection built.
    """
    from .lens_blocks import _snapshot  # noqa: PLC0415
    from .lens_prescription import optic_of  # noqa: PLC0415
    e = entry(entry_id, path)
    optic = optic_of(e.lens)
    spec = specification_of_entry(e, optic, name)
    construction = {"source": "lens collection", "entry": e.id, "title": e.title, "citation": e.citation,
                    "licence": e.licence, "origin": e.origin}
    return Lens(spec, optic, [_snapshot(optic, spec, "from the lens collection")], construction), e


def _entry_summary(e: CollectionEntry) -> Dict[str, Any]:
    return {"entry": e.id, "title": e.title, "kind": e.kind, "citation": e.citation, "licence": e.licence,
            "notices": list(e.notices), "credit": e.credit, "patents": list(e.patents), "stated": dict(e.stated),
            "checks": dict(e.checks), "in_default_search": in_default_search(e), "notes": list(e.notes),
            "confirmed_by": confirmation_text(c) if (c := confirmation_of(e.id)) else None,
            "patent_note": PATENT_NOTE}


@block(inputs={"entry_id": (TEXT, "the design's id in the lens collection (designs.id), as find or "
                                  "query_collection gives it"),
               "name": (TEXT, "what the lens is called; empty: the entry's id")},
       outputs={"lens": (LENS, "the design, its citation kept with it"),
                "prescription": (LENS_PRESCRIPTION, "its record, with its citation"),
                "entry": (JSON, "where it comes from: citation, licence, notices, credit, patents, what the record "
                                "states, the focal-length check, the converter's notes")})
def lens_from_collection(entry_id: str, name: str = "") -> Dict[str, Any]:
    """A published design from the lens collection (built on this machine), as a lens.

    Raises:
        BlockTypeError: no collection built, or no such entry.
    """
    try:
        lens, e = open_entry(entry_id, name)
    except (KeyError, FileNotFoundError) as exc:
        raise BlockTypeError(f"lens_from_collection: {exc}") from None
    return {"lens": lens, "prescription": e.lens, "entry": _entry_summary(e)}


# --- the agent's tools ---------------------------------------------------------------------------------------------

def _ok(data: Any) -> Dict[str, Any]:
    return {"status": "ok", "data": data}


def _error(message: str) -> Dict[str, str]:
    return {"status": "error", "message": message}


_NOT_BUILT = ("No lens collection is built on this machine. Install the source with "
              "`pip install \"ray-tracing-shapely-optiland[collection]\"`, then build it with "
              "`python -m ray_tracing_shapely_optiland.lens_collection build` (about a minute).")


def describe_collection_schema() -> Dict[str, Any]:
    """The lens collection's index for query_collection: its tables (designs, glasses, notes, refused), what a row
    is, each column's meaning; the source, its version and the counts. Without a built collection, the tables and
    how to build it."""
    data: Dict[str, Any] = {"tables": describe_index(), "citing": "Give a design's citation (designs.citation) "
                            "with any answer that uses it.", "default_search": "in_default_search = 1: checked "
                            "within 1 %, no blank glass, a known licence."}
    try:
        conn = open_index()
    except FileNotFoundError:
        data["built"] = False
        data["how_to_build"] = _NOT_BUILT
        return _ok(data)
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")
    try:
        data["built"] = True
        data["meta"] = dict(conn.execute('SELECT key, value FROM "meta"').fetchall())
        data["counts"] = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in describe_index()}
        data["counts"]["in_default_search"] = conn.execute(
            'SELECT COUNT(*) FROM "designs" WHERE in_default_search = 1').fetchone()[0]
    finally:
        conn.close()
    return _ok(data)


def query_collection(sql: str) -> Dict[str, Any]:
    """Run a read-only SQL SELECT against the lens collection's index (describe_collection_schema for the tables).
    Results are capped at 200 rows: aggregate or use LIMIT.

    Args:
        sql: A SQL SELECT query string.
    """
    import sqlite3  # noqa: PLC0415

    from ray_tracing_shapely.analysis.agentic_db import execute_query  # noqa: PLC0415
    try:
        conn = open_index()
    except FileNotFoundError:
        return _error(_NOT_BUILT)
    try:
        return _ok(execute_query(conn, sql))
    except ValueError as e:
        return _error(str(e))
    except sqlite3.OperationalError as e:
        return _error(f"SQL error: {e}")
    except Exception as e:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(e).__name__}: {e}")
    finally:
        conn.close()


def open_collection_design(entry_id: str, name: Optional[str] = None) -> Dict[str, Any]:
    """Open a design of the lens collection as a lens the lens tools can name (describe_lens, query_lens, ...), and
    say where it comes from: its citation, licence, patents, what the record states and the focal-length check.

    Args:
        entry_id: The design's id (designs.id).
        name: What the lens tools call it; the entry's id by default.
    """
    from .lens_agentic import set_lens_context  # noqa: PLC0415
    try:
        lens, e = open_entry(entry_id, name or "")
    except FileNotFoundError:
        return _error(_NOT_BUILT)
    except KeyError as exc:
        return _error(str(exc.args[0]) if exc.args else str(exc))
    except Exception as exc:  # noqa: BLE001 -- a tool answers with the error, never raises (C-AGENT-01)
        return _error(f"{type(exc).__name__}: {exc}")
    key = set_lens_context(lens, name=name or e.id)
    s = lens.spec
    return _ok({"name": key, "focal_length": s.focal_length, "f_number": s.f_number,
                "half_field_deg": s.half_field_deg, **_entry_summary(e)})


COLLECTION_TOOLS = [
    (describe_collection_schema, "Describe the lens collection (published lens designs, mostly from patents, built "
                                 "on this machine from os-optics-lens) for query_collection: the tables designs "
                                 "(focal length, F-number, field, elements, licence, patents, the focal-length check, "
                                 "the citation), glasses, notes and refused, each column's meaning, and the counts. "
                                 "Start here to find a lens by its numbers.",
     {"type": "object", "properties": {}, "required": []}),
    (query_collection, "Run a read-only SQL SELECT against the lens collection (describe_collection_schema first): "
                       "one row per design, glass, note or refused record. Filter on in_default_search = 1 unless "
                       "asked otherwise; give the citation of any design used. Results capped at 200 rows.",
     {"type": "object", "properties": {"sql": {"type": "string", "description": "A SQL SELECT query."}},
      "required": ["sql"]}),
    (open_collection_design, "Open one design of the lens collection as an imaging lens the lens tools can then "
                                "name (describe_lens, lens_aberrations, query_lens, ...). Answers its citation, "
                                "licence, patents, what the record states and the check; say the citation when "
                                "reporting on it.",
     {"type": "object", "properties": {"entry_id": {"type": "string", "description": "The design's id, "
                                                    "designs.id (lens-...)."},
                                       "name": {"type": "string", "description": "What the lens tools call it; "
                                                "the entry's id by default."}},
      "required": ["entry_id"]}),
]


def main(argv: Optional[List[str]] = None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(prog="python -m ray_tracing_shapely_optiland.lens_collection",
                                 description="Build the lens collection from the installed os-optics-lens and "
                                             "check it in Optiland.")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="convert, then check")
    b.add_argument("--out", type=Path, default=None, help="the collection folder (default: the cache folder)")
    b.add_argument("--no-check", action="store_true", help="convert only")
    b.add_argument("--allow-other-version", action="store_true",
                   help="build from an os-optics-lens release other than the pinned one")
    c = sub.add_parser("check", help="check a built collection again")
    c.add_argument("--out", type=Path, default=None)
    st = sub.add_parser("stock", help="fetch optoparts' stock lenses (pinned commit), list each lens once, check them")
    st.add_argument("--out", type=Path, default=None, help="the stock folder (default: the cache folder)")
    st.add_argument("--from", dest="source", type=Path, default=None,
                    help="read a checkout of optoparts instead of downloading it")
    st.add_argument("--no-check", action="store_true", help="convert only")
    args = ap.parse_args(argv)
    if args.command == "stock":
        from ray_tracing_shapely.optical_elements.imaging.stock_sources import OPTOPARTS_TERMS  # noqa: PLC0415
        print(OPTOPARTS_TERMS, file=sys.stderr, flush=True)
        manifest = build_stock_list(args.out, source=args.source, check=not args.no_check, progress=True)
    elif args.command == "build":
        manifest = build(args.out, check=not args.no_check, allow_other_version=args.allow_other_version,
                         progress=True)
    else:
        manifest = check_collection(args.out, progress=True)
    print(json.dumps(manifest, indent=1))
    return 0


__all__ = ["COLLECTION_TOOLS", "EFL_TOLERANCE", "PATENT_NOTE", "STOCK_TRACE_TOLERANCE", "build", "check_collection", "check_entry",
           "build_stock_list", "check_stock", "describe_collection_schema", "lens_from_collection", "main", "open_collection_design", "open_entry",
           "query_collection", "specification_of_entry"]


if __name__ == "__main__":
    raise SystemExit(main())
