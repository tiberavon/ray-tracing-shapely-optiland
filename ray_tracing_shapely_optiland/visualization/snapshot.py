"""
Python-specific module: snapshot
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
SNAPSHOT -- a static picture of a 3D scene, and rays coloured by path
===============================================================================
The interactive view (jupyter_viewer.view_in_notebook) needs a live kernel:
a saved notebook shows nothing where it was. This module renders the same
vtkRenderer off-screen to PNG bytes, which a notebook keeps in its output
(``IPython.display.Image(data=...)``), at a camera given in world terms.

Optiland's NSQRays3D colours rays by source, bounce or segment. To show a
collimator's channels and its stray light, rays are coloured by the path
they took instead: ``ray_polylines`` makes one polyline per ray, with the
faces it met, from the headless splitter (``events.split_rays``), and
``polyline_actor`` draws a set of them in one colour.

Richer pictures, several views of one scene: ``show_views`` renders the
renderer from the named ``VIEWS`` (an oblique one in perspective, the axis
views in parallel projection) into one matplotlib figure, with colour bars.
``colour_by_height`` colours every face in a renderer by its world z on one
single-hue ramp (``height_cmap``); ``height_field_actor`` draws a face given
as a grid of world points (NaN cells left out), for faces no component
renderer draws; ``polyline_actor_by_value`` colours each ray by a value, a
signed angle from ``segment_angles`` on a diverging map with a grey midpoint
(``angle_cmap``); ``trim_ends`` shortens a ray's far ends (its source, its
detector) so the optics fill the picture.

vtk only: no trame, no window, no display (C-BRIDGE-05: the bridge itself
never imports this module).
===============================================================================
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..events import ESCAPED, split_rays


def ray_polylines(events, end_length: float = 0.0) -> List[Tuple[Tuple[str, ...], np.ndarray]]:
    """One polyline per ray of an Optiland event log (``ray_paths["events"]``).

    Args:
        events: The structured event array, any order.
        end_length: A ray that escapes ends at its last event; extend it this
            far along its last direction (0: leave it).

    Returns:
        [(path, points)]: the component names the ray met after its birth
        (``""`` is a detector, ``"escaped"`` an escape), and its (k, 3) world points.
    """
    out = []
    for ray in split_rays(events):
        pts = ray.points
        if end_length > 0.0 and ray.path and ray.path[-1] == ESCAPED:
            pts = np.vstack([pts, pts[-1] + end_length * ray.directions[-1]])
        out.append((ray.path, pts))
    return out


def polyline_actor(paths: Sequence[np.ndarray], color: Tuple[float, float, float],
                   width: float = 1.0, opacity: float = 1.0):
    """A vtkActor drawing every (k, 3) polyline in ``paths`` in one colour."""
    import vtk  # noqa: PLC0415

    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    lines = vtk.vtkCellArray()
    for p in paths:
        ids = []
        for xyz in np.asarray(p, dtype=float):
            ids.append(points.InsertNextPoint(*xyz))
        if len(ids) >= 2:
            lines.InsertNextCell(len(ids), ids)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetLineWidth(width)
    prop.SetOpacity(opacity)
    return actor


def polyline_actor_by_value(paths: Sequence[np.ndarray], values: Sequence[float],
                            value_range: Tuple[float, float], cmap=None, width: float = 1.0,
                            opacity: float = 1.0):
    """A vtkActor drawing each (k, 3) polyline in ``paths`` in the colour of its value
    in ``values`` on ``cmap`` (a matplotlib colormap; default ``angle_cmap()``) over
    ``value_range``; values outside take the end colours."""
    import vtk  # noqa: PLC0415

    cmap = angle_cmap() if cmap is None else cmap
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    lines = vtk.vtkCellArray()
    scalars = vtk.vtkDoubleArray()
    for p, value in zip(paths, values):
        ids = [points.InsertNextPoint(*xyz) for xyz in np.asarray(p, dtype=float)]
        if len(ids) >= 2:
            lines.InsertNextCell(len(ids), ids)
            scalars.InsertNextValue(float(value))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)
    poly.GetCellData().SetScalars(scalars)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetScalarModeToUseCellData()
    mapper.SetLookupTable(_lookup_table(cmap, value_range))
    mapper.SetScalarRange(*value_range)
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetLineWidth(width)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def segment_angles(paths: Sequence[np.ndarray], axis: int = 0, segment: int = -1,
                   down: Sequence[float] = (0.0, 0.0, -1.0)) -> np.ndarray:
    """Each polyline's angle in degrees, in the plane of world ``axis`` (0: x, 1: y)
    and ``down``, of its ``segment``-th segment (-1: the last) from ``down``:
    positive leaning towards +axis. NaN for a polyline of one point."""
    d0 = np.asarray(down, dtype=float) / np.linalg.norm(down)
    out = np.full(len(paths), np.nan)
    for i, p in enumerate(paths):
        p = np.asarray(p, dtype=float)
        if len(p) < 2:
            continue
        seg = np.diff(p, axis=0)[segment]
        out[i] = np.degrees(np.arctan2(seg[axis], seg @ d0))
    return out


def height_field_actor(x: np.ndarray, y: np.ndarray, z: np.ndarray, opacity: float = 0.6,
                       color: Tuple[float, float, float] = (0.6, 0.75, 0.95)):
    """A vtkActor drawing a face given as a grid of world points (x, y, z: (n, m)
    arrays), one quad a cell; a cell with any NaN corner is left out (a face
    trimmed to an outline)."""
    import vtk  # noqa: PLC0415

    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    n, m = z.shape
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    pts = np.column_stack([x.ravel(), y.ravel(), np.nan_to_num(z).ravel()])
    for xyz in pts:
        points.InsertNextPoint(*xyz)
    bad = ~np.isfinite(z)
    cells = vtk.vtkCellArray()
    for i in range(n - 1):
        for j in range(m - 1):
            if bad[i, j] or bad[i + 1, j] or bad[i + 1, j + 1] or bad[i, j + 1]:
                continue
            quad = vtk.vtkQuad()
            for k, idx in enumerate((i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1)):
                quad.GetPointIds().SetId(k, idx)
            cells.InsertNextCell(quad)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def height_cmap():
    """The ramp for a face's height: one hue, light to dark (matplotlib's Greens,
    its near-white end cut off so a low face still shows on white)."""
    from matplotlib import colormaps  # noqa: PLC0415
    from matplotlib.colors import ListedColormap  # noqa: PLC0415

    return ListedColormap(colormaps["Greens"](np.linspace(0.3, 0.95, 256)), name="height")


def angle_cmap():
    """The map for a signed angle: purple (negative) through grey (zero) to orange
    (positive). The grey midpoint stays visible on white, as a ray at 0 must."""
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    return LinearSegmentedColormap.from_list("angle", ["#5e3c99", "#8c8c8c", "#e66101"])


def _lookup_table(cmap, value_range: Tuple[float, float], n: int = 256):
    import vtk  # noqa: PLC0415

    lut = vtk.vtkLookupTable()
    lut.SetNumberOfTableValues(n)
    lut.SetRange(*value_range)
    for i, rgba in enumerate(cmap(np.linspace(0.0, 1.0, n))):
        lut.SetTableValue(i, *rgba[:3], 1.0)
    lut.Build()
    return lut


def colour_by_height(renderer, cmap=None, value_range: Optional[Tuple[float, float]] = None,
                     relative: bool = False, wall: float = 0.3) -> Tuple[float, float]:
    """Colour every face (an actor with polygons) in ``renderer`` by its points'
    world z on ``cmap`` (default ``height_cmap()``), over ``value_range`` (default:
    all the faces' z, so one colour bar holds for all). With ``relative``, each face
    by its height above its own lowest point instead (a face's relief, which one z
    scale across a thick lens hides). Lines (rays) are left alone, and so are a
    solid's walls (faces whose mean |n_z| is below ``wall``), drawn faint grey and
    kept out of the range.

    Returns:
        The (low, high) z range used, for the colour bar.
    """
    import vtk  # noqa: PLC0415
    from vtk.util import numpy_support  # noqa: PLC0415

    cmap = height_cmap() if cmap is None else cmap
    faces = []
    actors = renderer.GetActors()
    actors.InitTraversal()
    for _ in range(actors.GetNumberOfItems()):
        actor = actors.GetNextActor()
        mapper = actor.GetMapper()
        if mapper is None:
            continue
        mapper.Update()
        data = mapper.GetInput()
        if not isinstance(data, vtk.vtkPolyData) or data.GetNumberOfPolys() + data.GetNumberOfStrips() == 0:
            continue
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(data)
        normals.ComputeCellNormalsOn()
        normals.ComputePointNormalsOff()
        normals.SplittingOff()
        normals.ConsistencyOff()
        normals.AutoOrientNormalsOff()
        normals.Update()
        cell_n = numpy_support.vtk_to_numpy(normals.GetOutput().GetCellData().GetNormals())
        rot = np.array([[actor.GetMatrix().GetElement(i, j) for j in range(3)] for i in range(3)])
        if np.mean(np.abs(cell_n @ rot[2])) < wall:
            actor.GetProperty().SetColor(0.8, 0.8, 0.8)
            actor.GetProperty().SetOpacity(0.15)
            mapper.ScalarVisibilityOff()
            continue
        copy = vtk.vtkPolyData()
        copy.DeepCopy(data)
        local = numpy_support.vtk_to_numpy(copy.GetPoints().GetData()).astype(float)
        matrix = np.array([[actor.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
        z = local @ matrix[2, :3] + matrix[2, 3]
        if relative:
            z = z - z.min()
        faces.append((actor, mapper, copy, z))
    if not faces:
        return (0.0, 1.0)
    if value_range is None:
        lo = min(float(z.min()) for *_, z in faces)
        hi = max(float(z.max()) for *_, z in faces)
        value_range = (lo, hi if hi > lo else lo + 1.0)
    lut = _lookup_table(cmap, value_range)
    for actor, mapper, copy, z in faces:
        copy.GetPointData().SetScalars(numpy_support.numpy_to_vtk(np.ascontiguousarray(z), deep=1))
        if mapper.GetNumberOfInputConnections(0):
            mapper.RemoveAllInputConnections(0)
        mapper.SetInputData(copy)
        mapper.SetScalarModeToUsePointData()
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(*value_range)
        mapper.ScalarVisibilityOn()
        prop = actor.GetProperty()        # mostly ambient: the colour is the height, the shading only the form
        prop.SetAmbient(0.55)
        prop.SetDiffuse(0.5)
        prop.SetSpecular(0.0)
    return tuple(value_range)


def _oblique(azimuth_deg: float, elevation_deg: float) -> Tuple[float, float, float]:
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return (float(np.cos(e) * np.cos(a)), float(np.cos(e) * np.sin(a)), float(np.sin(e)))


#: Named views for ``show_views``: (direction from the scene to the camera, the
#: world direction shown upwards, parallel projection, the panel's title).
VIEWS = {
    "oblique": (_oblique(-60.0, 25.0), (0.0, 0.0, 1.0), False, "oblique"),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), True, "from above (x →, y ↑)"),
    "side": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), True, "from −y (x →, z ↑)"),
    "end": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), True, "from +x (y →, z ↑)"),
    "below": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), True, "from below (x ←, y ↑)"),
}


def snapshot_array(renderer, size: Tuple[int, int] = (600, 450), *,
                   direction: Sequence[float] = (0.0, 0.0, 1.0),
                   view_up: Sequence[float] = (0.0, 0.0, 1.0),
                   parallel: bool = False, zoom: float = 1.0) -> np.ndarray:
    """Render ``renderer`` off-screen from ``direction`` (scene to camera), the
    scene fitted, and return the picture as an (h, w, 3) uint8 array."""
    import vtk  # noqa: PLC0415
    from vtk.util import numpy_support  # noqa: PLC0415

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)
    window.SetSize(*size)
    camera = renderer.GetActiveCamera()
    camera.SetParallelProjection(bool(parallel))
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetPosition(*d)
    camera.SetViewUp(*view_up)
    renderer.ResetCamera()
    camera.Zoom(zoom)
    renderer.ResetCameraClippingRange()
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.SetInputBufferTypeToRGB()
    grab.Update()
    image = grab.GetOutput()
    w, h, _ = image.GetDimensions()
    rgb = numpy_support.vtk_to_numpy(image.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3].copy()
    window.RemoveRenderer(renderer)
    window.Finalize()
    return rgb


def _crop(picture: np.ndarray, pad: int = 6) -> np.ndarray:
    """The picture cut to what is drawn on its white background, with ``pad`` pixels kept round it."""
    drawn = np.argwhere((picture < 248).any(axis=2))
    if not len(drawn):
        return picture
    (r0, c0), (r1, c1) = drawn.min(axis=0), drawn.max(axis=0)
    h, w = picture.shape[:2]
    return picture[max(r0 - pad, 0):min(r1 + pad + 1, h), max(c0 - pad, 0):min(c1 + pad + 1, w)]


def show_views(renderer, views: Sequence[str] = ("oblique", "top", "side", "end"), *,
               size: Tuple[int, int] = (700, 700), colour_bars: Sequence[Tuple[str, object, Tuple[float, float]]] = (),
               title: Optional[str] = None, columns: Optional[int] = None, zoom: float = 1.0,
               width: float = 10.5):
    """The scene in ``renderer`` from each of ``views`` (names in ``VIEWS``, or
    (direction, view_up, parallel, title) tuples), as one matplotlib figure ``width``
    inches wide, with a horizontal colour bar for each (label, cmap, (low, high)) in
    ``colour_bars``. Each view is cut to what it draws; ``columns`` (default: one row
    for tall scenes, two columns otherwise) sets the layout.

    Returns:
        The figure (shown by the notebook as any other).
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.cm import ScalarMappable  # noqa: PLC0415
    from matplotlib.colors import Normalize  # noqa: PLC0415

    specs = [VIEWS[v] if isinstance(v, str) else v for v in views]
    pictures = [_crop(snapshot_array(renderer, size, direction=direction, view_up=up, parallel=parallel, zoom=zoom))
                for direction, up, parallel, _ in specs]
    aspects = [p.shape[0] / p.shape[1] for p in pictures]
    if columns is None:
        columns = len(specs) if float(np.median(aspects)) > 1.3 else 2
    columns = min(columns, len(specs))
    rows = -(-len(specs) // columns)
    panel_w = width / columns
    panel_h = float(np.clip(panel_w * max(aspects), 1.5, 7.0))
    head, label, slot = (0.55 if title else 0.1), 0.3, 0.7      # inches: the title, a panel's label, a colour bar
    bars = slot * len(colour_bars) + (0.15 if colour_bars else 0.0)
    height = head + rows * (panel_h + label) + bars
    fig = plt.figure(figsize=(width, height))
    for k, (picture, (_, _, _, name)) in enumerate(zip(pictures, specs)):
        r, c = divmod(k, columns)
        top = height - head - r * (panel_h + label) - label
        ax = fig.add_axes((c / columns, (top - panel_h) / height, 1.0 / columns, panel_h / height))
        ax.imshow(picture)
        ax.set_anchor("N")                      # the picture under its label, whatever its shape
        ax.set_axis_off()
        ax.text(0.5, 1.0 + 0.08 / panel_h, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=10)
    for k, (bar_label, cmap, (lo, hi)) in enumerate(colour_bars):
        y = 0.3 + slot * (len(colour_bars) - 1 - k)
        cax = fig.add_axes((0.2, y / height, 0.6, 0.13 / height))
        fig.colorbar(ScalarMappable(Normalize(lo, hi), cmap), cax=cax, orientation="horizontal")
        cax.set_title(bar_label, fontsize=9, pad=2)
        cax.tick_params(labelsize=8)
    if title:
        fig.text(0.5, 1.0 - 0.15 / height, title, ha="center", va="top", fontsize=11)
    return fig


def trim_ends(paths: Sequence[np.ndarray], first: Optional[float] = None,
              last: Optional[float] = None) -> List[np.ndarray]:
    """Each polyline with its first segment cut to ``first`` (its end kept: a ray
    coming from a far source) and its last to ``last`` (its start kept: a ray going
    to a far detector), each only if longer; directions are unchanged, so an angle
    from ``segment_angles`` is the same before and after."""
    out = []
    for p in paths:
        p = np.array(p, dtype=float)
        if len(p) >= 2:
            if first is not None:
                d = p[0] - p[1]
                n = np.linalg.norm(d)
                if n > first:
                    p[0] = p[1] + d * (first / n)
            if last is not None:
                d = p[-1] - p[-2]
                n = np.linalg.norm(d)
                if n > last:
                    p[-1] = p[-2] + d * (last / n)
        out.append(p)
    return out


def snapshot_png(renderer, size: Tuple[int, int] = (1200, 800), *,
                 focal_point: Optional[Sequence[float]] = None,
                 direction: Optional[Sequence[float]] = None,
                 view_up: Sequence[float] = (0.0, 0.0, 1.0),
                 distance: Optional[float] = None) -> bytes:
    """Render ``renderer`` off-screen and return the picture as PNG bytes.

    Args:
        size: (width, height) in pixels.
        focal_point: The world point the camera looks at (default: the scene's centre).
        direction: The world direction from the focal point to the camera
            (default: the renderer's own camera).
        view_up: The world direction shown upwards.
        distance: Camera to focal point (default: fit the scene).
    """
    import vtk  # noqa: PLC0415

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)
    window.SetSize(*size)
    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    if focal_point is None:
        focal_point = camera.GetFocalPoint()
    if direction is not None:
        d = np.asarray(direction, dtype=float)
        d = d / np.linalg.norm(d)
        dist = distance if distance is not None else camera.GetDistance()
        camera.SetFocalPoint(*focal_point)
        camera.SetPosition(*(np.asarray(focal_point, dtype=float) + dist * d))
        camera.SetViewUp(*view_up)
    elif distance is not None:
        camera.SetFocalPoint(*focal_point)
        camera.SetDistance(distance)
    renderer.ResetCameraClippingRange()
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetWriteToMemory(1)
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    data = writer.GetResult()
    png = bytes(memoryview(data))
    window.Finalize()
    return png


def group_polylines(polylines, groups: Dict[str, object]) -> Dict[str, List[np.ndarray]]:
    """Sort ``ray_polylines`` output into named groups: ``groups`` maps a name to a
    predicate on a ray's path; a ray goes to the first group that accepts it."""
    out: Dict[str, List[np.ndarray]] = {name: [] for name in groups}
    for path, pts in polylines:
        for name, accepts in groups.items():
            if accepts(path):
                out[name].append(pts)
                break
    return out


__all__ = ["VIEWS", "angle_cmap", "colour_by_height", "group_polylines", "height_cmap", "height_field_actor",
           "polyline_actor", "polyline_actor_by_value", "ray_polylines", "segment_angles", "show_views",
           "snapshot_array", "snapshot_png", "trim_ends"]
