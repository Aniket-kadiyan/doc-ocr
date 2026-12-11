"""Convert DWG, DXF and STEP drawings to PDF so the viewer can open them.

Browsers cannot read CAD files, and the rest of the app (viewer, scans,
checksheets, exports) is built around PDF pages. Rather than teach every
stage a new format, an uploaded CAD file is converted once into a vector PDF
and then handled exactly like any other PDF drawing.

DWG is a closed binary format, so it is first turned into DXF by
``tools/dwg2dxf``, a small converter built on ACadSharp (MIT). Converters
with copyleft or proprietary licences (LibreDWG, the ODA File Converter) are
deliberately not used. DXF is then drawn with ezdxf: one PDF page per
paper-space layout that has content, or a single page of model space when
there are none. Everything is drawn black on white, because
CAD colours such as yellow or cyan are close to invisible on paper and to OCR.

STEP holds a 3D model rather than a drawing, so it is projected into a
single sheet of first-angle views (front, top, left side and isometric) with
hidden lines dashed. This uses OpenCascade through its OCP bindings
(cadquery-ocp: Apache-2.0 bindings over LGPL-2.1 OpenCascade with its linking
exception). A model carries no dimension callouts, so the page shows only
geometry.
"""

from __future__ import annotations

import io
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

DEFAULT_MAX_CAD_BYTES = 128 * 1024 * 1024
DEFAULT_CONVERT_TIMEOUT_SECONDS = 180
# Entities drawn once every block reference is expanded. Part drawings hold
# a few thousand (12.5k draws in 6 s); a factory layout held ~920k and ran
# for over ten minutes and gigabytes of memory without producing a page.
MAX_DRAWN_ENTITIES = 200_000

# Model space has no paper size, so it is fitted inside an A1 sheet: large
# enough that small callouts stay legible at the viewer's render scale.
MODEL_SPACE_LONG_SIDE_MM = 841.0
MODEL_SPACE_SHORT_SIDE_MM = 594.0
MM_PER_INCH = 25.4

BINARY_DXF_SENTINEL = b"AutoCAD Binary DXF\r\n\x1a\x00"
STEP_SENTINEL = b"ISO-10303-21;"
STEP_SUFFIXES = {".step": "step", ".stp": "step"}


class CadDocumentError(ValueError):
    """A CAD file cannot be identified or converted."""


class CadViewerDrawing(NamedTuple):
    """A drawing as the browser's CAD viewer reads it."""

    dxf: bytes
    # (min x, min y, max x, max y) of the drawing's content, in drawing units,
    # leaving out stray objects far away from it.
    content_bounds: tuple[float, ...] | None
    # Usual height of its text, in drawing units; scans render at a scale
    # that makes this legible.
    text_height: float | None


def detect_cad_format(
    data: bytes,
    filename: str = "",
    *,
    max_bytes: int = DEFAULT_MAX_CAD_BYTES,
) -> str:
    """Identify a DWG, DXF or STEP file from its contents."""

    if not data:
        raise CadDocumentError("The CAD file is empty")
    if len(data) > max_bytes:
        raise CadDocumentError(
            f"The CAD file is larger than the {max_bytes // (1024 * 1024)} MB limit"
        )

    suffix = Path(filename or "").suffix.casefold()
    # Every DWG starts with its version tag, "AC1015" for AutoCAD 2000 etc.
    if data[:4] == b"AC10" or data[:4] == b"AC2." or data[:6] == b"AC1.40":
        actual = "dwg"
    elif data.lstrip()[: len(STEP_SENTINEL)] == STEP_SENTINEL:
        actual = "step"
    elif data.startswith(BINARY_DXF_SENTINEL):
        actual = "dxf"
    elif b"SECTION" in data[:4096] and (
        b"HEADER" in data[:4096] or b"ENTITIES" in data[:65536]
    ):
        actual = "dxf"
    else:
        raise CadDocumentError("Only DWG, DXF and STEP CAD files are supported")

    declared = {".dwg": "dwg", ".dxf": "dxf", **STEP_SUFFIXES}.get(suffix)
    if declared and declared != actual:
        raise CadDocumentError(
            f"The file contents are {actual.upper()}, but its name says {suffix[1:].upper()}"
        )
    return actual


def _dwg_converter(configured: str | None = None) -> str | None:
    # An explicit setting wins outright, so a wrong path is reported instead
    # of being quietly replaced by some other converter. Reading the
    # environment here (rather than at import time) respects .env loading.
    configured = configured or os.getenv("DWG2DXF_ACADSHARP")
    if configured:
        return configured
    executable = "dwg2dxf-acadsharp.exe" if os.name == "nt" else "dwg2dxf-acadsharp"
    candidates = [shutil.which(executable)]
    # Self-contained builds land in tools/dwg2dxf/dist/<runtime id>/ (see its
    # README); only this machine's runtime can run.
    system = {"Darwin": "osx", "Linux": "linux", "Windows": "win"}.get(platform.system(), "")
    machine = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(
        platform.machine().casefold(), ""
    )
    if system and machine:
        candidates.append(
            str(
                Path(__file__).resolve().parent.parent
                / "tools" / "dwg2dxf" / "dist" / f"{system}-{machine}" / executable
            )
        )
    return next((path for path in candidates if path and Path(path).is_file()), None)


def _run(
    command: list[str],
    timeout_seconds: int = DEFAULT_CONVERT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise CadDocumentError(
            f"DWG conversion took longer than {timeout_seconds} s"
        ) from error
    except OSError as error:
        # Not executable, or built for another operating system or CPU.
        raise CadDocumentError(
            f"The DWG converter on the server could not be started: {error.strerror or error}"
        ) from error


def _dwg_to_dxf(
    dwg_path: Path,
    work_dir: Path,
    *,
    converter_path: str | None = None,
    timeout_seconds: int = DEFAULT_CONVERT_TIMEOUT_SECONDS,
) -> tuple[Path, str]:
    """The converted DXF and what the converter printed."""

    converter = _dwg_converter(converter_path)
    if not converter:
        raise CadDocumentError(
            "DWG support needs the dwg2dxf-acadsharp converter on the server "
            "(build tools/dwg2dxf), or save the drawing as DXF or PDF"
        )
    if not Path(converter).is_file():
        raise CadDocumentError(
            "The DWG converter set in DWG2DXF_ACADSHARP on the server does not exist"
        )

    # A fixed name, so a DXF given to the converter is never overwritten.
    produced = work_dir / "converted.dxf"
    result = _run(
        [converter, str(dwg_path), str(produced)],
        timeout_seconds=timeout_seconds,
    )
    if result.returncode != 0 or not produced.exists() or produced.stat().st_size == 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()[-1:] or ["no output"]
        raise CadDocumentError(f"Could not convert the DWG file: {detail[0]}")
    return produced, result.stdout or ""


def _reported(converter_output: str, name: str, count: int) -> tuple[float, ...] | None:
    """Numbers the converter printed on its ``<name> <values...>`` line."""

    for line in converter_output.splitlines():
        parts = line.split()
        if len(parts) == count + 1 and parts[0] == name:
            try:
                return tuple(float(value) for value in parts[1:])
            except ValueError:
                return None
    return None


def _read_dxf(path: Path):
    from ezdxf import recover
    from ezdxf.lldxf.const import DXFStructureError

    try:
        # recover repairs what it can; DXF written by converters is often untidy.
        doc, _auditor = recover.readfile(str(path))
    except (IOError, DXFStructureError) as error:
        raise CadDocumentError(f"Could not read the DXF drawing: {error}") from error
    return doc


def _drawn_entity_count(doc) -> int:
    """Entities in every layout with block references expanded.

    Counted from the block definitions, once each, so this takes milliseconds
    where expanding the references themselves takes minutes.
    """

    per_block: dict[str, int] = {}

    def count(entities) -> int:
        total = 0
        for entity in entities:
            total += 1
            if entity.dxftype() != "INSERT":
                continue
            name = entity.dxf.name
            if name not in per_block:
                per_block[name] = 0  # a block that inserts itself counts once
                block = doc.blocks.get(name)
                per_block[name] = count(block) if block is not None else 0
            copies = max(1, entity.dxf.get("row_count", 1)) * max(1, entity.dxf.get("column_count", 1))
            total += copies * per_block[name] + len(entity.attribs)
        return total

    return sum(count(doc.layouts.get(name)) for name in doc.layout_names_in_taborder())


def _viewport_shows_model(viewport, model_extents) -> bool:
    """Whether a viewport looks at any model-space geometry."""

    # id 1 is the sheet's own viewport and status 0 means switched off.
    if viewport.dxf.id == 1 or viewport.dxf.status == 0:
        return False
    if not model_extents.has_data:
        return False
    plan_view = (
        tuple(viewport.dxf.view_direction_vector) == (0, 0, 1)
        and tuple(viewport.dxf.view_target_point) == (0, 0, 0)
        and not viewport.dxf.view_twist_angle
    )
    if not plan_view:
        return True  # 3D or twisted views are not cheap to bound; trust them.
    view_height = viewport.dxf.view_height
    view_width = view_height * viewport.dxf.width / max(viewport.dxf.height, 1e-9)
    center = viewport.dxf.view_center_point
    low, high = model_extents.extmin, model_extents.extmax
    return (
        center.x - view_width / 2 <= high.x
        and center.x + view_width / 2 >= low.x
        and center.y - view_height / 2 <= high.y
        and center.y + view_height / 2 >= low.y
    )


def _drawable_layouts(doc) -> list:
    """Paper-space sheets that have content, else model space."""

    from ezdxf import bbox

    model_extents = bbox.extents(doc.modelspace(), fast=True)
    sheets = [
        layout
        for name in doc.layout_names_in_taborder()
        if name.casefold() != "model"
        for layout in [doc.paperspace(name)]
        # A sheet holding only viewports onto empty model space would be a
        # blank page; the model itself is the better page then.
        if any(
            entity.dxftype() != "VIEWPORT" or _viewport_shows_model(entity, model_extents)
            for entity in layout
        )
    ]
    return sheets or [doc.modelspace()]


def _page_size_inches(layout) -> tuple[float, float]:
    if not layout.is_modelspace:
        width, height = layout.dxf.paper_width, layout.dxf.paper_height
        if layout.dxf.plot_rotation in (1, 3):
            width, height = height, width
        if width and height and width > 1 and height > 1:
            return width / MM_PER_INCH, height / MM_PER_INCH

    from ezdxf import bbox

    extents = bbox.extents(layout, fast=True)
    if extents.has_data and extents.size.x > 0 and extents.size.y > 0:
        return _sheet_for_aspect(extents.size.x / extents.size.y)
    return _sheet_for_aspect(MODEL_SPACE_LONG_SIDE_MM / MODEL_SPACE_SHORT_SIDE_MM)


def _sheet_for_aspect(aspect: float) -> tuple[float, float]:
    """An A1-sized page in inches with the given width/height ratio."""

    if aspect >= 1:
        width = MODEL_SPACE_LONG_SIDE_MM
        height = min(MODEL_SPACE_SHORT_SIDE_MM, width / aspect)
        width = height * aspect
    else:
        height = MODEL_SPACE_LONG_SIDE_MM
        width = min(MODEL_SPACE_SHORT_SIDE_MM, height * aspect)
        height = width / aspect
    return width / MM_PER_INCH, height / MM_PER_INCH


def _render_pdf(doc) -> tuple[bytes, int]:
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import (
        BackgroundPolicy,
        ColorPolicy,
        Configuration,
        LineweightPolicy,
    )
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    config = Configuration(
        background_policy=BackgroundPolicy.WHITE,
        color_policy=ColorPolicy.BLACK,
        lineweight_policy=LineweightPolicy.RELATIVE,
    )
    layouts = _drawable_layouts(doc)
    output = io.BytesIO()
    with PdfPages(output) as pdf:
        for layout in layouts:
            page_size = _page_size_inches(layout)
            figure = Figure(figsize=page_size)
            axes = figure.add_axes((0, 0, 1, 1))
            context = RenderContext(doc)
            context.set_current_layout(layout)
            Frontend(context, MatplotlibBackend(axes), config=config).draw_layout(
                layout, finalize=True
            )
            # finalize() resizes the figure to its own default; restore the sheet.
            figure.set_size_inches(page_size)
            axes.set_position((0, 0, 1, 1))
            pdf.savefig(figure, facecolor="white")
    return output.getvalue(), len(layouts)


# First-angle views as (label, viewing direction, sheet x direction). The
# direction points from the model towards the viewer; sheet y follows from
# the two, so every view keeps the model's Z (or the plan's Y) upright.
STEP_VIEWS = (
    ("FRONT VIEW", (0, -1, 0), (1, 0, 0)),
    ("TOP VIEW", (0, 0, 1), (1, 0, 0)),
    ("LEFT SIDE VIEW", (-1, 0, 0), (0, -1, 0)),
    ("ISOMETRIC VIEW", (1, -1, 1), (1, 1, 0)),
)
STEP_VIEW_GAP = 0.25  # between views, as a share of the largest view side


def _read_step(path: Path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise CadDocumentError("Could not read the STEP file")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise CadDocumentError("The STEP file contains no 3D geometry")
    return shape


def _projected_polylines(shape, compound, deflection: float) -> list[list[tuple[float, float]]]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    polylines = []
    if compound is None or compound.IsNull():
        return polylines
    # OCP 7.8 exposes the edge cast as Edge_s. Newer bindings also use Edge.
    as_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s
    explorer = TopExp_Explorer(compound, TopAbs_EDGE)
    while explorer.More():
        curve = BRepAdaptor_Curve(as_edge(explorer.Current()))
        points = GCPnts_QuasiUniformDeflection(curve, deflection)
        if points.IsDone() and points.NbPoints() > 1:
            polylines.append(
                [
                    (point.X(), point.Y())
                    for point in (points.Value(i) for i in range(1, points.NbPoints() + 1))
                ]
            )
        explorer.Next()
    return polylines


def _project_step_views(shape) -> list[tuple[str, list, list]]:
    """Visible and hidden edges of each view, in sheet coordinates (mm)."""

    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_PolyAlgo, HLRBRep_PolyHLRToShape

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        raise CadDocumentError("The STEP file contains no 3D geometry")
    low, high = box.CornerMin(), box.CornerMax()
    size = max(high.X() - low.X(), high.Y() - low.Y(), high.Z() - low.Z(), 1e-6)
    deflection = size * 2e-4
    # Hidden lines are removed on a fine mesh. The exact algorithm draws
    # true curves but took 40-90 s on threaded parts where this takes < 1 s.
    BRepMesh_IncrementalMesh(shape, size * 5e-4, False, 0.2, True)

    views = []
    for label, direction, x_direction in STEP_VIEWS:
        algo = HLRBRep_PolyAlgo(shape)
        algo.Projector(
            HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*direction), gp_Dir(*x_direction)))
        )
        algo.Update()
        edges = HLRBRep_PolyHLRToShape()
        edges.Update(algo)
        visible = [
            line
            for compound in (edges.VCompound(), edges.OutLineVCompound())
            for line in _projected_polylines(shape, compound, deflection)
        ]
        hidden = [
            line
            for compound in (edges.HCompound(), edges.OutLineHCompound())
            for line in _projected_polylines(shape, compound, deflection)
        ]
        views.append((label, visible, hidden))
    if not any(visible for _label, visible, _hidden in views):
        raise CadDocumentError("The STEP file contains no drawable edges")
    return views


def _bounds(lines) -> tuple[float, float, float, float]:
    xs = [x for line in lines for x, _y in line]
    ys = [y for line in lines for _x, y in line]
    if not xs:
        return 0.0, 0.0, 0.0, 0.0
    return min(xs), min(ys), max(xs), max(ys)


def _layout_step_views(views) -> list[tuple[str, list, list]]:
    """Shift each view into its first-angle place on one sheet.

    The top view sits below the front view and the left side view to its
    right, sharing the front view's X and Z so features line up across
    views; the isometric view fills the remaining corner.
    """

    bounds = [_bounds(visible + hidden) for _label, visible, hidden in views]
    largest = max(max(b[2] - b[0], b[3] - b[1]) for b in bounds) or 1.0
    gap = largest * STEP_VIEW_GAP
    front, top, side, iso = bounds
    offsets = [
        (0.0, 0.0),
        (0.0, (front[1] - gap) - top[3]),
        ((front[2] + gap) - side[0], 0.0),
        ((front[2] + gap) - iso[0], (front[1] - gap) - iso[3]),
    ]
    return [
        (
            label,
            [[(x + dx, y + dy) for x, y in line] for line in visible],
            [[(x + dx, y + dy) for x, y in line] for line in hidden],
        )
        for (label, visible, hidden), (dx, dy) in zip(views, offsets)
    ]


def _render_step_pdf(shape) -> tuple[bytes, int]:
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    views = _layout_step_views(_project_step_views(shape))
    left, bottom, right, top = _bounds(
        [line for _label, visible, hidden in views for line in visible + hidden]
    )
    margin = max(right - left, top - bottom) * 0.06
    left, bottom, right, top = left - margin, bottom - margin, right + margin, top + margin
    page_size = _sheet_for_aspect((right - left) / max(top - bottom, 1e-9))

    figure = Figure(figsize=page_size)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_axis_off()
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)
    axes.set_aspect("equal")
    label_height = margin * 0.3
    for label, visible, hidden in views:
        axes.add_collection(LineCollection(hidden, colors="black", linewidths=0.35, linestyles=(0, (4, 2))))
        axes.add_collection(LineCollection(visible, colors="black", linewidths=0.8))
        view_left, view_bottom, view_right, _view_top = _bounds(visible + hidden)
        axes.text(
            (view_left + view_right) / 2,
            view_bottom - label_height,
            label,
            ha="center",
            va="top",
            fontsize=14,
        )
    output = io.BytesIO()
    with PdfPages(output) as pdf:
        pdf.savefig(figure, facecolor="white")
    return output.getvalue(), 1


def convert_cad_to_dxf(
    data: bytes,
    filename: str = "",
    *,
    max_bytes: int = DEFAULT_MAX_CAD_BYTES,
    timeout_seconds: int = DEFAULT_CONVERT_TIMEOUT_SECONDS,
    converter_path: str | None = None,
) -> CadViewerDrawing:
    """Return a DWG or DXF drawing as DXF for the browser's CAD viewer.

    The converter writes UTF-8 DXF (browsers cannot read the ANSI code pages
    of older DXF) and widens hatch patterns too dense to draw. A DXF that the
    converter cannot handle, or that arrives without one installed, is still
    viewable as it is, without bounds or text height.
    """

    source_format = detect_cad_format(data, filename, max_bytes=max_bytes)
    if source_format == "step":
        raise CadDocumentError("STEP models open as drawn views, not in the CAD viewer")
    with tempfile.TemporaryDirectory(prefix="cad-") as work:
        work_dir = Path(work)
        source = work_dir / f"drawing.{source_format}"
        source.write_bytes(data)
        try:
            produced, output = _dwg_to_dxf(
                source,
                work_dir,
                converter_path=converter_path,
                timeout_seconds=timeout_seconds,
            )
        except CadDocumentError:
            if source_format == "dxf":
                return CadViewerDrawing(data, None, None)
            raise
        text_height = _reported(output, "text-height", 1)
        return CadViewerDrawing(
            produced.read_bytes(),
            _reported(output, "content-bounds", 4),
            text_height[0] if text_height else None,
        )


def convert_cad_to_pdf(
    data: bytes,
    filename: str = "",
    *,
    max_bytes: int = DEFAULT_MAX_CAD_BYTES,
    timeout_seconds: int = DEFAULT_CONVERT_TIMEOUT_SECONDS,
    converter_path: str | None = None,
) -> tuple[bytes, int]:
    """Return a PDF of the drawing and its page count."""

    source_format = detect_cad_format(data, filename, max_bytes=max_bytes)
    with tempfile.TemporaryDirectory(prefix="cad-") as work:
        work_dir = Path(work)
        source = work_dir / f"drawing.{source_format}"
        source.write_bytes(data)
        if source_format == "step":
            shape = _read_step(source)
            try:
                return _render_step_pdf(shape)
            except CadDocumentError:
                raise
            except Exception as error:  # OpenCascade raises its own exception types
                raise CadDocumentError(f"Could not draw the STEP model: {error}") from error
        dxf_path = (
            _dwg_to_dxf(
                source,
                work_dir,
                converter_path=converter_path,
                timeout_seconds=timeout_seconds,
            )[0]
            if source_format == "dwg"
            else source
        )
        doc = _read_dxf(dxf_path)
        drawn = _drawn_entity_count(doc)
        if drawn > MAX_DRAWN_ENTITIES:
            raise CadDocumentError(
                f"This drawing is too complex to open here ({drawn:,} entities, "
                f"the limit is {MAX_DRAWN_ENTITIES:,}). Plot the sheet you need "
                "to PDF from your CAD program and upload the PDF."
            )
        try:
            return _render_pdf(doc)
        except CadDocumentError:
            raise
        except Exception as error:  # ezdxf/matplotlib raise many unrelated types
            raise CadDocumentError(f"Could not draw the CAD file: {error}") from error
