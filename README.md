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
- **Designing a nonimaging optic on the light.** A nonimaging optic and the lens after it are judged on the light
  that is there: the LED's own rays traced through the real parts in 3D, read where the light is wanted.
  - `nonimaging_on_light`: any 2D design (a TIR cup, an RR lens, an RXI) revolved and traced in 3D with its LED, a
    chip under its dome (`DomedChip`) or a maker's rayfile placed by its apparent source (`rayfile_led.RayfileLed`),
    scored by the light merit with its standard error and shaped on it (`NonimagingOnLight`), never ending worse
    than its start; a trial that cannot be built is refused. Searches run as stored sweeps, and a search's
    configuration can name a rayfile as its LED (`source_from`). The design can be shaped through lenses placed after
    it, and the chain traced with the lenses as solids.
  - The field along the chain measured in 3D (`setup_trace.segments_3d` with the core's `measured_field_3d`), run as
    a sweep.
  - Blocks for the graph editor (`light_blocks`): the LED (`led_package`, `rayfile_led`), where the light is wanted
    (`light_task`), the 3D trace (`trace_on_light`), its readings (`light_reading`, `light_by_face`, `plane_light`,
    `accepted_light`), the route with the étendue limit first (`route`), a TIR cup by its free proportions
    (`tir_cup_free`), and the long steps (`field_on_light`, `design_on_light`, `lenses_on_light`) sent to workers and
    stored, read back the next time (`light_jobs`). `trace_3d` lit by an LED is the same trace, ray for ray.
  - The light recipe (`light_recipe`, a flow): the source, the task with its étendue limit, the route, the design
    read in 3D and shaped on the light, lenses designed in turn, the field and claims, each decision on record with
    the design it made.
  - A rayfile in lumens traced in watts (`RayfileSource`), converted by the spectrum it is traced with.
- **Sweeps.** A revolved scene traced over many configurations in seeded chunks, locally or on Modal
  (`RevolvedSweepSpec`). An interrupted sweep resumes from its finished chunks with the same result.
- **Imaging lenses** (`imaging`, `lens_*`), with the core's `optical_elements.imaging` algebra, following Sasián's
  *Introduction to Lens Design*, Shannon's *The Art and Science of Optical Design* and Kidger's *Fundamental
  Optical Design* and *Intermediate Optical Design*:
  - a lens from a prescription or a specification (`prescription_optic`, `lens_design`), its glasses from a catalogue
    or held at a book's printed indices (`catalogue.printed_glass`);
  - optimisation by Optiland and in Shannon's stages (`lens_staged`); evaluation (`lens_evaluation`: MTF, Strehl,
    the sine condition), stress, pupils and systems, ghosts by three routes, zoom configurations, mirrors,
    miniature and stock lenses;
  - tolerancing from per-surface tables by Monte Carlo, with compensators and any measure (`lens_tolerance`), run as
    stored sweeps;
  - a lens's operating point (`lens_operating`: through-focus MTF, best focus, stopped down, used conjugates) and its
    relative illumination by four routes, the 3D trace among them (`lens_radiometry`);
  - the light a nonimaging optic hands over, as a lens's job: a gate as a specification
    (`lens_design.specification_from_gate`), the share of the gate's light a lens accepts, telecentric and with
    the best field lens (`lens_radiometry.accepted_etendue`), and conic lenses shaped on that light, not on
    sharpness, over every zoom position (`light_lenses`);
  - vignetting from the clear apertures (`lens_vignetting`); the lens as a 2D section (`lens_section`), revolved and
    traced in 3D, or traced in 2D into an agent context of its own, its faces named as the lens's surfaces, for
    ghost paths, the rim that stops a ray, edge hits and TIR (`traced_section`, `trace_lens_section`); blocks and read-only agent tools for the design steps (`lens_blocks`, `lens_agentic`);
  - any lens the builders make read back as the core's `LensPrescription` record and rebuilt from it exactly
    (`lens_prescription`), and asked by SQL: thirteen tables (surfaces, paraxial rays, aberrations by order, real
    rays, spots, MTF, foci, stress, merit items, tolerances, ghosts) each filled by the function that computes it
    when a query names it, with the stop shift, the sums' sensitivity and the limiting order (`lens_db`, the agent
    tools `query_lens` and `describe_lens_schema`);
  - Kidger's checks: the Seidel table from Optiland's own aimed chief ray (`lens_tables`), ray fans and the
    wavefront measured beside Optiland's (`lens_measures`), an afocal image judged in angle (`lens_afocal`), a
    material of a band beyond the visible refused where its data stops (`catalogue.band_material`), and a
    catadioptric lens with each face used twice kept as one record, its obscuration by real rays and each face
    drawn once (`lens_catadioptric`);
  - from Kidger's *Intermediate Optical Design*: Buchdahl's fifth-order coefficients surface by surface, each
    surface's row the change in the real rays' expansion across it, mirrors included with the index signed after
    each reflection (`lens_buchdahl`), and a merit function of
    weighted items in a design program's order, its rays found from their image-space cosines, with edge and
    clear-radius limits (`lens_merit`), and where each colour focuses, paraxially, at its best and zone by zone,
    for a lens's secondary spectrum and spherochromatism (`lens_colour`), and an afocal lens's wavefront from a
    plane and its coma by the sine condition's output height (`lens_afocal`), and a zoom listing built at each of
    its positions as its own lens (`lens_zoom.listing_optic`), and a decentred listing built in absolute coordinates,
    traced by real rays and focused by two close ones (`lens_decentred`), and test-plate fitting one surface at a
    time with the rest reoptimised (`lens_staged.fit_test_plates`);
  - the design flow (`lens_recipe`, `LensRecipeFlow`): the books' common recipe as fixed steps, from the
    specification and layout through the Petzval budget, the groups, glass and thickness to a staged optimisation,
    the limits and the tolerances, each step's decision and numbers recorded;
  - glass for a model-glass lens (`lens_general.choose_glass`: the nearest catalogue glass by index and Abbe number),
    the core's rule lenses checked against Optiland's trace and sums, and generated starting points from
    `optiland.design` (`starting_points`, with the `design` extra).
  - the real wavefront surface by surface (`lens_wavefront`): the Zernike terms each surface adds, from one trace of
    real rays, adding up to Optiland's own; and the Seidel coefficients in the same terms;
  - the lens collection (`lens_collection`, with the `collection` extra): published designs built into a collection
    on the user's machine, each checked in Optiland, searched by parameters or SQL and opened as a lens with its
    citation; and stock lenses from optoparts, each part's focal length checked in Optiland, for `substitute`.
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
- [`imaging_measures`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/imaging_measures.md) and [`imaging_agentic`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/imaging_agentic.md), beside the core's [`imaging_algebra`](https://github.com/tiberavon/ray-tracing-shapely/blob/master/dev_doc/architecture/components/imaging_algebra.md)

The sibling package [`optiland-sms`](https://github.com/tiberavon/optiland-sms) is an Optiland plugin for the
sequential engine (a profile's spline span as a surface). This package works in the non-sequential engine.

## Install

```bash
pip install ray-tracing-shapely-optiland
pip install "ray-tracing-shapely-optiland[notebook]"   # with the inline notebook viewer
pip install "ray-tracing-shapely-optiland[design]"     # with generated starting points (protolens, torch)
```

Python 3.11 or newer, `ray_tracing_shapely` 0.7.2 or newer, Optiland 0.7.1 or newer. From a checkout:
`pip install -e ".[dev]"`.

## Citing

Cite this package and ray-tracing-shapely. `CITATION.cff` has the metadata for both.

- This package: [doi:10.5281/zenodo.24418339](https://doi.org/10.5281/zenodo.24418339) (the concept DOI, which
  resolves to the latest release; each release has its own DOI).
- ray-tracing-shapely: [doi:10.5281/zenodo.23991020](https://doi.org/10.5281/zenodo.23991020).

`catalogue_index` reads a glass from Optiland's copy of the [refractiveindex.info](https://refractiveindex.info)
database, which is in the public domain (CC0); its Schott glasses come from Schott's catalogue in Zemax AGF form.

**Published lens designs.** The lens collection converts the designs of
[os-optics-lens](https://github.com/JunLin615/os-optics-lens) (MIT, with a notice for some records; release
0.4.0), most of them transcribed from patents' numerical examples, into lens records. None of that data ships
with this project: the user installs the source (`pip install "ray-tracing-shapely-optiland[collection]"`), and
the collection is built on the user's machine with the source's licence and notice files beside it. Each lens
carries its own citation (the patent or file it was transcribed from, the record and its revision), and the
records credited to a person keep the credit. A published prescription may be studied and simulated; making or
selling the lens may need a licence while its patent is in force.

## Licence

Apache-2.0. See `NOTICE.txt`.
