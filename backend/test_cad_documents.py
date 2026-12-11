"""DWG/DXF drawings are converted to a PDF the viewer opens like any other."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ezdxf
import pypdfium2 as pdfium

from cad_documents import (
    CadDocumentError,
    _dwg_converter,
    convert_cad_to_dxf,
    convert_cad_to_pdf,
    detect_cad_format,
)

SAMPLE_DWG = b"AC1032" + b"\0" * 4096


def sample_dxf() -> bytes:
    doc = ezdxf.new("R2018", setup=True)
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (200, 0), (200, 100), (0, 100)], close=True)
    # Yellow on white would vanish from the page without the black colour policy.
    msp.add_circle((60, 50), 20, dxfattribs={"color": 2})
    msp.add_text("%%c40.00", height=6).set_placement((40, 80))
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode()


def sample_step() -> bytes:
    """A block with a blind hole, written by OpenCascade itself."""

    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    block = BRepPrimAPI_MakeBox(100, 60, 40).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 30, 20), gp_Dir(0, 0, 1)), 10, 30).Shape()
    writer = STEPControl_Writer()
    writer.Transfer(BRepAlgoAPI_Cut(block, hole).Shape(), STEPControl_AsIs)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "block.step"
        writer.Write(str(path))
        return path.read_bytes()


def page_count(pdf: bytes) -> int:
    return len(pdfium.PdfDocument(pdf))


class DetectCadFormatTest(unittest.TestCase):
    def test_identifies_dwg_and_dxf_by_content(self):
        self.assertEqual(detect_cad_format(b"AC1032" + b"\0" * 32, "a.dwg"), "dwg")
        self.assertEqual(detect_cad_format(sample_dxf(), "a.dxf"), "dxf")
        self.assertEqual(detect_cad_format(b"ISO-10303-21;\nHEADER;", "a.stp"), "step")
        self.assertEqual(detect_cad_format(b"ISO-10303-21;\nHEADER;", "a.STEP"), "step")

    def test_enforces_the_configured_size_limit(self):
        with self.assertRaisesRegex(CadDocumentError, "1 MB limit"):
            detect_cad_format(
                b"AC1015" + b"\0" * (1024 * 1024),
                "large.dwg",
                max_bytes=1024 * 1024,
            )

    def test_rejects_mislabelled_and_unknown_files(self):
        with self.assertRaisesRegex(CadDocumentError, "contents are DWG"):
            detect_cad_format(b"AC1015" + b"\0" * 32, "a.dxf")
        with self.assertRaisesRegex(CadDocumentError, "contents are STEP"):
            detect_cad_format(b"ISO-10303-21;\nHEADER;", "a.dxf")
        with self.assertRaisesRegex(CadDocumentError, "contents are DXF"):
            detect_cad_format(sample_dxf(), "a.step")
        with self.assertRaisesRegex(CadDocumentError, "Only DWG, DXF and STEP"):
            detect_cad_format(b"%PDF-1.7", "a.dwg")
        with self.assertRaisesRegex(CadDocumentError, "empty"):
            detect_cad_format(b"", "a.dwg")


class ConvertCadToPdfTest(unittest.TestCase):
    def test_dxf_model_space_becomes_one_pdf_page(self):
        pdf, pages = convert_cad_to_pdf(sample_dxf(), "part.dxf")
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertEqual((pages, page_count(pdf)), (1, 1))

        page = pdfium.PdfDocument(pdf)[0]
        width, height = page.get_size()
        # Fitted to A1 at the drawing's 2:1 aspect.
        self.assertAlmostEqual(width / height, 2.0, delta=0.05)
        self.assertGreater(width, 2000)

        # The yellow circle is drawn dark, not faint.
        image = page.render(scale=0.5).to_pil().convert("L")
        self.assertLess(image.getextrema()[0], 80)

    def test_sheet_of_viewports_onto_nothing_falls_back_to_model_space(self):
        doc = ezdxf.read(io.StringIO(sample_dxf().decode()))
        sheet = doc.paperspace(doc.layout_names_in_taborder()[1])
        sheet.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")
        # Looks far away from the part, so the sheet would print blank.
        sheet.add_viewport(center=(210, 150), size=(300, 200), view_center_point=(5000, 5000), view_height=100)
        stream = io.StringIO()
        doc.write(stream)

        pdf, pages = convert_cad_to_pdf(stream.getvalue().encode(), "part.dxf")
        width, height = pdfium.PdfDocument(pdf)[0].get_size()
        self.assertEqual(pages, 1)
        # The 2:1 model page, not the A3 sheet.
        self.assertAlmostEqual(width / height, 2.0, delta=0.05)

    def test_sheet_with_a_viewport_onto_the_part_stays_the_page(self):
        doc = ezdxf.read(io.StringIO(sample_dxf().decode()))
        sheet = doc.paperspace(doc.layout_names_in_taborder()[1])
        sheet.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")
        sheet.add_viewport(center=(210, 150), size=(300, 200), view_center_point=(100, 50), view_height=120)
        stream = io.StringIO()
        doc.write(stream)

        pdf, pages = convert_cad_to_pdf(stream.getvalue().encode(), "part.dxf")
        width, height = pdfium.PdfDocument(pdf)[0].get_size()
        self.assertEqual(pages, 1)
        self.assertAlmostEqual(width, 420 / 25.4 * 72, delta=1)
        self.assertAlmostEqual(height, 297 / 25.4 * 72, delta=1)

    def test_drawing_too_heavy_to_draw_is_refused_before_rendering(self):
        # Drawn, nested blocks multiply: a factory layout of 27 MB expanded to
        # ~920k entities and ran for over ten minutes without finishing.
        doc = ezdxf.new("R2018")
        block = doc.blocks.new("MACHINE")
        for i in range(1000):
            block.add_line((i, 0), (i, 10))
        for i in range(300):
            doc.modelspace().add_blockref("MACHINE", (0, i * 20))
        stream = io.StringIO()
        doc.write(stream)

        with mock.patch("cad_documents._render_pdf") as render:
            with self.assertRaisesRegex(CadDocumentError, "too complex.*PDF"):
                convert_cad_to_pdf(stream.getvalue().encode(), "layout.dxf")
        render.assert_not_called()

    def test_dxf_needs_no_dwg_converter(self):
        with mock.patch("cad_documents._dwg_converter", return_value=None):
            _pdf, pages = convert_cad_to_pdf(sample_dxf(), "part.dxf")
        self.assertEqual(pages, 1)

    def test_dwg_without_converter_explains_what_is_missing(self):
        with mock.patch("cad_documents._dwg_converter", return_value=None):
            with self.assertRaisesRegex(CadDocumentError, "dwg2dxf-acadsharp"):
                convert_cad_to_pdf(SAMPLE_DWG, "sheet.dwg")


class DwgConverterDiscoveryTest(unittest.TestCase):
    def test_configured_path_wins_and_a_wrong_one_is_reported(self):
        missing = str(Path(__file__).parent / "no-such-converter")
        with mock.patch.dict(os.environ, {"DWG2DXF_ACADSHARP": missing}):
            self.assertEqual(_dwg_converter(), missing)
            with self.assertRaisesRegex(CadDocumentError, "DWG2DXF_ACADSHARP .* does not exist"):
                convert_cad_to_pdf(SAMPLE_DWG, "sheet.dwg")

    def test_converter_that_cannot_start_is_a_cad_error(self):
        # Not executable here, like a binary for another OS or CPU.
        with tempfile.NamedTemporaryFile(suffix="-dwg2dxf") as stub:
            with mock.patch.dict(os.environ, {"DWG2DXF_ACADSHARP": stub.name}):
                with self.assertRaisesRegex(CadDocumentError, "could not be started"):
                    convert_cad_to_pdf(SAMPLE_DWG, "sheet.dwg")

    def test_no_bundled_build_is_guessed_for_an_unknown_platform(self):
        environ = {key: value for key, value in os.environ.items() if key != "DWG2DXF_ACADSHARP"}
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch("shutil.which", return_value=None),
            mock.patch("platform.system", return_value="FreeBSD"),
        ):
            self.assertIsNone(_dwg_converter())


class ConvertDwgTest(unittest.TestCase):
    def test_converter_output_is_rendered_without_a_binary_fixture(self):
        def fake_run(command, *, timeout_seconds):
            Path(command[2]).write_bytes(sample_dxf())
            return mock.Mock(returncode=0, stdout="", stderr="")

        with (
            mock.patch("cad_documents._dwg_converter", return_value="/converter"),
            mock.patch("cad_documents.Path.is_file", return_value=True),
            mock.patch("cad_documents._run", side_effect=fake_run),
        ):
            pdf, pages = convert_cad_to_pdf(SAMPLE_DWG, "sheet.dwg")

        self.assertEqual((pages, page_count(pdf)), (1, 1))

    def test_converter_failure_is_reported_without_private_drawing_data(self):
        failed = mock.Mock(
            returncode=1,
            stdout="",
            stderr="unsupported DWG object",
        )
        with (
            mock.patch("cad_documents._dwg_converter", return_value="/converter"),
            mock.patch("cad_documents.Path.is_file", return_value=True),
            mock.patch("cad_documents._run", return_value=failed),
            self.assertRaisesRegex(CadDocumentError, "unsupported DWG object"),
        ):
            convert_cad_to_pdf(SAMPLE_DWG, "broken.dwg")


class ConvertStepTest(unittest.TestCase):
    def test_model_becomes_one_page_of_labelled_views(self):
        pdf, pages = convert_cad_to_pdf(sample_step(), "block.step")

        self.assertEqual((pages, page_count(pdf)), (1, 1))
        text = pdfium.PdfDocument(pdf)[0].get_textpage().get_text_range()
        for label in ("FRONT VIEW", "TOP VIEW", "LEFT SIDE VIEW", "ISOMETRIC VIEW"):
            self.assertIn(label, text)

    def test_hidden_hole_is_dashed_in_front_and_visible_from_above(self):
        from cad_documents import _project_step_views, _read_step

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "block.step"
            path.write_bytes(sample_step())
            views = {label: (visible, hidden) for label, visible, hidden in _project_step_views(_read_step(path))}

        def spans_hole(lines):
            # The hole is x 20..40; every edge of the block lies outside that.
            return any(all(19 <= x <= 41 for x, _y in line) for line in lines)

        front_visible, front_hidden = views["FRONT VIEW"]
        self.assertTrue(spans_hole(front_hidden))
        self.assertFalse(spans_hole(front_visible))
        self.assertTrue(spans_hole(views["TOP VIEW"][0]))

    def test_unreadable_model_is_a_cad_error(self):
        with self.assertRaisesRegex(CadDocumentError, "STEP"):
            convert_cad_to_pdf(b"ISO-10303-21;\nHEADER;\nnot a model", "broken.stp")


if __name__ == "__main__":
    unittest.main()


def hatched_dxf() -> bytes:
    """A part-sized and a site-sized ANSI31 hatch, in old (R2000) DXF."""

    doc = ezdxf.new("R2000")
    msp = doc.modelspace()
    for name, size in (("PART", 100), ("SITE", 100_000)):
        hatch = msp.add_hatch(dxfattribs={"layer": name})
        hatch.set_pattern_fill("ANSI31", scale=1)
        hatch.paths.add_polyline_path([(0, 0), (size, 0), (size, size), (0, size)])
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode()


class ConvertCadToDxfTest(unittest.TestCase):
    def converted_by(self, run):
        return (
            mock.patch("cad_documents._dwg_converter", return_value="/converter"),
            mock.patch("cad_documents.Path.is_file", return_value=True),
            mock.patch("cad_documents._run", side_effect=run),
        )

    def test_dwg_and_dxf_both_come_back_as_the_converter_wrote_them(self):
        commands = []

        def fake_run(command, *, timeout_seconds):
            commands.append(command)
            Path(command[2]).write_bytes(b"converted")
            return mock.Mock(returncode=0, stdout="", stderr="")

        patches = self.converted_by(fake_run)
        with patches[0], patches[1], patches[2]:
            self.assertEqual(convert_cad_to_dxf(SAMPLE_DWG, "sheet.dwg"), (b"converted", None, None))
            self.assertEqual(convert_cad_to_dxf(sample_dxf(), "part.dxf"), (b"converted", None, None))
        # A DXF is rewritten to a new file, never over its own input.
        self.assertTrue(commands[1][1].endswith(".dxf"))
        self.assertNotEqual(commands[1][1], commands[1][2])

    def test_dxf_opens_unchanged_without_a_working_converter(self):
        dxf = sample_dxf()
        with mock.patch("cad_documents._dwg_converter", return_value=None):
            self.assertEqual(convert_cad_to_dxf(dxf, "part.dxf"), (dxf, None, None))

        failed = mock.Mock(returncode=1, stdout="", stderr="bad table")
        patches = self.converted_by(lambda command, *, timeout_seconds: failed)
        with patches[0], patches[1], patches[2]:
            self.assertEqual(convert_cad_to_dxf(dxf, "part.dxf"), (dxf, None, None))

    def test_content_bounds_and_text_height_reported_by_the_converter_come_back(self):
        def fake_run(command, *, timeout_seconds):
            Path(command[2]).write_bytes(b"converted")
            return mock.Mock(
                returncode=0,
                stdout="content-bounds -1.5 2 300 400.25\ntext-height 17.5\n",
                stderr="",
            )

        patches = self.converted_by(fake_run)
        with patches[0], patches[1], patches[2]:
            drawing = convert_cad_to_dxf(SAMPLE_DWG, "sheet.dwg")
        self.assertEqual(drawing.content_bounds, (-1.5, 2.0, 300.0, 400.25))
        self.assertEqual(drawing.text_height, 17.5)

    def test_dwg_still_needs_the_converter(self):
        with mock.patch("cad_documents._dwg_converter", return_value=None):
            with self.assertRaisesRegex(CadDocumentError, "dwg2dxf-acadsharp"):
                convert_cad_to_dxf(SAMPLE_DWG, "sheet.dwg")

    def test_step_models_are_not_cad_viewer_drawings(self):
        with self.assertRaisesRegex(CadDocumentError, "STEP"):
            convert_cad_to_dxf(b"ISO-10303-21;\nHEADER;", "part.stp")

    @unittest.skipUnless(_dwg_converter(), "dwg2dxf-acadsharp is not built on this machine")
    def test_real_converter_writes_utf8_and_widens_only_site_sized_patterns(self):
        dxf, bounds, text_height = convert_cad_to_dxf(hatched_dxf(), "plan.dxf")
        doc = ezdxf.read(io.StringIO(dxf.decode("utf-8")))
        self.assertEqual(bounds, (0, 0, 100_000, 100_000))
        self.assertIsNone(text_height)  # the plan has no text
        self.assertGreaterEqual(doc.dxfversion, "AC1021")  # UTF-8 DXF
        hatches = {hatch.dxf.layer: hatch for hatch in doc.modelspace().query("HATCH")}
        self.assertEqual(hatches["PART"].dxf.pattern_scale, 1)
        # ~44k pattern lines across 100 m; widened until under 20k.
        self.assertGreater(hatches["SITE"].dxf.pattern_scale, 1)
