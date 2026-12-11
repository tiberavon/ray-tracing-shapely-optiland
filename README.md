# ray-tracing-shapely-optiland

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24418339.svg)](https://doi.org/10.5281/zenodo.24418339)

3D verification of [`ray_tracing_shapely`](https://github.com/tiberavon/ray-tracing-shapely)
designs with [Optiland](https://github.com/optiland/optiland)'s non-sequential ray tracer.
A 2D design is handed over as a `profile.json`: its outline, the role and mechanism of
every surface, and the light it is designed for. Here it becomes a 3D scene, is traced,
and comes back.

## What it does

- **Solids and sheets from a profile.**
  - **An extruded profile** becomes a solid with polygon end caps.
  - **A revolved profile** becomes a solid or a mirror of revolution, each surface the one
    exact Optiland geometry it describes: planes, cones, conics (zones and azimuth cuts
    included), and two this package adds, a spline of revolution and an even asphere of
    revolution.
  - **Every stored point and normal is checked** against the surface built from it.
  - **Free-form solids**: a profile's spline extruded exactly (`ExtrudedSplineGeometry`), and
    plates and lenses whose faces are B-spline height fields (`BSplineSurfaceGeometry`,
    `FreeformPlateSolid`, `FreeformLensSolid`), traced exactly and, under Optiland's torch
    backend, differentiably in their heights.
  - **Köhler optics in 3D**: a pair of lenslet plates, one shifted or turned
    (`pair_components`), and a dome of Köhler cells over a source, each of its two faces one
    exact surface (`ShellDomeSolid`).
  - **Grooved mirrors**: a mirror of revolution cut into radial V grooves
    (`GroovedReflective`), which spreads each die of a source round the axis. The grooves are
    taken as small beside the mirror.
  - **Built solids read back** to `profile.json` (`import_from_optiland`,
    `import_revolved_from_optiland`).
- **Assemblies on an axis.** A 2D scene's symmetry axis becomes a datum frame, and every
  element exported about it is placed relative to that frame, with the six offsets of a
  rigid body (`datum`). Moving or turning the datum moves the whole assembly, and
  `assembly_invariants` names the element that broke the symmetry, and by how much.
- **Sources.** A source specification from the profile is placed where the 2D scene had
  it. A measured LED's rayfile is traced ray for ray (`RayfileSource`).
- **2D against 3D.**
  - **`compare_2d_3d`** traces the same meridional rays in both engines and compares them
    face by face.
  - **`compare_slice_3d`** compares a rayfile's 2D slice with its own records traced in 3D.
  - **Both as flows** (`Compare2D3DFlow`, `SliceCompareFlow`), from profile files alone
    (lenses and other solids, revolved mirror sheets, a profile's rayfile source): an
    agent starts them by name, and their 2D and 3D traces run as jobs an executor follows,
    here or on Modal.
- **A third engine.** A collimator's designed faces in Optiland's sequential mode, for an
  independent check; free-form faces exported as Forbes Q2D or Q surfaces (fitted, checked in
  µm and µrad, refused outside tolerance) and traced there with NURBS ones, each hit checked
  against its face (`freeform_export`, `sequential_freeform`).
- **What the light did.**
  - **Event logs** cut into one record per ray, and persisted to SQLite for queries.
  - **Irradiance maps** on a plane past the optic, plotted with their sections, and a
    disc receiver's light in rings of equal area with its hotspot (`disc_profile`).
  - **One map per die** of a source (`per_die_maps_3d`), tallied as the rays cross the plane, so
    that millions of rays need no recording.
  - **A Köhler plate's light without rays**, as one lit patch per cell, beside its trace
    (`patch_prediction_3d`).
  - **Stray light, path by path** (`stray_3d`): the rays that reached a detector grouped by
    the faces they met and what happened at each (refraction, reflection, TIR, scatter,
    read from the logged directions), against the element's design paths. A profile's
    unfinished edges can be traced as glass, as the 2D scene traces them (`bare_glass`),
    and a face given a rough finish as Optiland's Harvey-Shack scatter (`harvey_face`).
  - **Static 3D pictures,** rendered off-screen so that they survive a saved notebook: a
    scene from four sides in one figure, faces coloured by height, rays by angle
    (`show_views`); and an inline-Jupyter viewer.
- **Sweeps.** A revolved scene traced over many configurations in seeded chunks, here or on
  Modal (`RevolvedSweepSpec`). Each chunk reports its progress, and a sweep that was interrupted
  resumes from the chunks it finished, with the result of an uninterrupted run.
- **Blocks for the graph editor.** The core's graph editor and its agents find this package's
  blocks once it is installed: a 2D scene made solid (`to_3d`), traced (`trace_3d`), read in
  watts (`reading_3d`), drawn (`view_3d`), and its far field tallied (`far_field`). A graph
  template adds them to a 2D graph.
- **Agent tools.** Read-only tools over a traced 3D scene and the 2D-against-3D comparison,
  registered into `ray_tracing_shapely`'s tool lists, and the two comparison flows,
  registered among the flows that can be started by name.

The components' own pages, in the `ray_tracing_shapely` repository, say what each part
guarantees:

- [`optiland_scene_bridge`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_scene_bridge.md)
- [`optiland_nsq_run_registry`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_nsq_run_registry.md)
- [`optiland_nsq_viewer`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_nsq_viewer.md)

Distinct from the sibling [`optiland-sms`](https://github.com/tiberavon/optiland-sms) package,
an Optiland plugin that makes a profile's spline span a surface of Optiland's sequential
engine, which Optiland finds by entry point. This package works in the non-sequential
engine, and is found through `ray_tracing_shapely`'s own docs, not Optiland's.

## Install

```bash
pip install ray-tracing-shapely-optiland
# or, for the inline-notebook viewer:
pip install "ray-tracing-shapely-optiland[notebook]"
```

Requires Python 3.11 or later, `ray_tracing_shapely` 0.4.10 or later and Optiland 0.6.3 or
later. From a checkout, `pip install -e ".[dev]"`.

## Citing

If you use this software, please cite it, and the ray-tracing-shapely project whose designs
it verifies. `CITATION.cff` carries the metadata for both; GitHub formats it from the *Cite
this repository* link.

This project: [doi:10.5281/zenodo.24418339](https://doi.org/10.5281/zenodo.24418339). That is
the *concept* DOI, which always resolves to the latest release. Each release also has its own
DOI, to cite when a result must be pinned to the exact version it came from.

ray-tracing-shapely: [doi:10.5281/zenodo.23991020](https://doi.org/10.5281/zenodo.23991020).

## Licence

Apache-2.0. See `NOTICE.txt`.
