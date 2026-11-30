"""Exercise the shared PDF read/render guard with independent documents."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from pdf_text_layer import _render_page, page_text_runs
from pdfium_runtime import open_pdf_page


def _pdf_with_text(text: str) -> bytes:
    content = f"BT /F1 12 Tf 10 80 Td ({text}) Tj ET\n".encode("ascii")
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 120]"
        b" /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"endstream",
    )
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, value in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii") + value + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def test_independent_pdf_reads_and_renders_use_the_same_guard() -> None:
    left = _pdf_with_text("123.45")
    right = _pdf_with_text("678.90")
    text_started = Event()
    render_started = Event()

    def read():
        text_started.set()
        return page_text_runs(left, dpi=72)[0]

    def render():
        render_started.set()
        return _render_page(right, 0, 72)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with open_pdf_page(left, 0):
            text_future = pool.submit(read)
            render_future = pool.submit(render)
            assert text_started.wait(2)
            assert render_started.wait(2)
            assert not text_future.done()
            assert not render_future.done()
        assert [run.text for run in text_future.result(timeout=2)] == ["123.45"]
        # The bitmap is independent of the closed PDFium page.
        image = render_future.result(timeout=2)
        assert image.size == (200, 120)
        darkest, lightest = image.getextrema()[0]
        assert darkest < 128 and lightest == 255
