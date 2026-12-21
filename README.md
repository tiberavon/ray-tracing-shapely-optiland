# ray-tracing-shapely-optiland

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24418339.svg)](https://doi.org/10.5281/zenodo.24418339)

The 3D bridge of [`ray_tracing_shapely`](https://github.com/tiberavon/ray-tracing-shapely) to
[Optiland](https://github.com/optiland/optiland)'s non-sequential ray tracer. A 2D design is passed as a
`profile.json` (its outline, the role of each surface, and the light it is designed for), built as a 3D scene,
traced, and returned.

## Contents

- **Solids and sheets from a profile.**
  - Extruded profiles become solids with polygon end caps.
  - Revolved profiles become solids or mirrors of revolution, each surface the exact Optiland geometry it
    describes: plane, cone, conic (with zones and azimuth cuts), and two surfaces added here, a spline of
    revolution and an even asphere of revolution.
  - Each stored point and normal is checked against the surface built from it.
  - Free-form solids: a profile's spline extruded exactly (`ExtrudedSplineGeometry`); plates and lenses with
    B-spline height-field faces (`BSplineSurfaceGeometry`, `FreeformPlateSolid`, `FreeformLensSolid`), traced
    exactly and, with Optiland's torch backend, differentiably in their heights.
  - Köhler optics: pairs of lenslet plates, one shifted or turned (`pair_components`); a dome of Köhler cells
    over a source, each face one exact surface (`ShellDomeSolid`).
  - Grooved mirrors: a mirror of revolution cut into radial V grooves (`GroovedReflective`).
  - Light pipes: a bent pipe as a circle swept along its centre line, its tip revolved about the last
    segment (`SweptProfileSolid`); a straight pipe, with its shaped tip and entry, as a solid of revolution.
  - Built solids read back to `profile.json` (`import_from_optiland`, `import_revolved_from_optiland`).
- **Assemblies on an axis.** A 2D scene's symmetry axis becomes a datum frame; each element exported about it is
  placed by the six offsets of a rigid body (`datum`). `assembly_invariants` names the element that breaks the
  symmetry and by how much.
- **Sources.** A profile's source specification placed where the 2D scene had it; a measured LED's rayfile traced
  ray for ray (`RayfileSource`).
- **2D against 3D.**
  - `compare_2d_3d`: the same meridional rays traced in both engines, compared face by face.
  - `compare_slice_3d`: a rayfile's 2D slice compared with its own records traced in 3D.
  - Both as flows (`Compare2D3DFlow`, `SliceCompareFlow`), started by name from profile files, with their traces
    run as executor jobs, locally or on Modal.
- **Sequential check.** A collimator's faces in Optiland's sequential mode; free-form faces exported as Forbes Q2D
  or Q surfaces (fitted, checked in µm and µrad, refused outside tolerance) and traced with NURBS faces, each hit
  checked against its face (`freeform_export`, `sequential_freeform`).
- **Results.**
  - Event logs split into one record per ray and stored in SQLite.
  - Irradiance maps on a plane with their sections; a disc receiver's light in equal-area rings with its hotspot
    (`disc_profile`).
  - One map per die of a source, tallied as rays cross the plane (`per_die_maps_3d`).
  - A Köhler plate's light as one lit patch per cell, beside its trace (`patch_prediction_3d`).
  - Stray light path by path (`stray_3d`): rays at a detector grouped by the faces they met and the event at
    each (refraction, reflection, TIR, scatter), against the element's design paths. Unfinished edges traced as
    glass (`bare_glass`); rough faces as Harvey-Shack scatter (`harvey_face`).
  - Static 3D pictures rendered off-screen: a scene from four sides, faces coloured by height, rays by angle
    (`show_views`); an inline Jupyter viewer.
- **Sweeps.** A revolved scene traced over many configurations in seeded chunks, locally or on Modal
  (`RevolvedSweepSpec`). An interrupted sweep resumes from its finished chunks with the same result.
- **Blocks for the graph editor.** Found by the core's graph editor and agents once installed: `to_3d` (a 2D scene
  made solid), `trace_3d`, `reading_3d` (watts), `view_3d`, `far_field`, `light_by_face_3d` (where the light went,
  face by face), `eye_exposure` and `irradiance_per_watt`. A graph template adds them to a 2D graph. `to_3d`
  extrudes or revolves a designed lens, prism or concentrator and a mirror; a plain glass of straight edges
  becomes a slab whose faces all refract, and an extruded blocker a black plate. `catalogue_index` gives a named
  catalogue glass's index at a wavelength, from Optiland's catalogue, for a 2D prism's or glass's index.
- **Agent tools.** Read-only tools over a traced 3D scene and the 2D-against-3D comparison, registered in
  `ray_tracing_shapely`'s tool lists; the two comparison flows, registered among the flows started by name.

Component pages, in the `ray_tracing_shapely` repository:

- [`optiland_scene_bridge`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_scene_bridge.md)
- [`optiland_nsq_run_registry`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_nsq_run_registry.md)
- [`optiland_nsq_viewer`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/optiland_nsq_viewer.md)

The sibling package [`optiland-sms`](https://github.com/tiberavon/optiland-sms) is an Optiland plugin for the
sequential engine (a profile's spline span as a surface). This package works in the non-sequential engine.

## Install

```bash
pip install ray-tracing-shapely-optiland
pip install "ray-tracing-shapely-optiland[notebook]"   # with the inline notebook viewer
```

Python 3.11 or newer, `ray_tracing_shapely` 0.6.1 or newer, Optiland 0.6.3 or newer. From a checkout:
`pip install -e ".[dev]"`.

## Citing

Cite this package and ray-tracing-shapely. `CITATION.cff` has the metadata for both.

- This package: [doi:10.5281/zenodo.24418339](https://doi.org/10.5281/zenodo.24418339) (the concept DOI, which
  resolves to the latest release; each release has its own DOI).
- ray-tracing-shapely: [doi:10.5281/zenodo.23991020](https://doi.org/10.5281/zenodo.23991020).

`catalogue_index` reads a glass from Optiland's copy of the [refractiveindex.info](https://refractiveindex.info)
database, which is in the public domain (CC0); its Schott glasses come from Schott's catalogue in Zemax AGF form.

## Licence

Apache-2.0. See `NOTICE.txt`.
