"""Serialize process-wide PDFium calls across OCR requests and scan workers."""

from contextlib import closing, contextmanager
from threading import RLock
from typing import Any, Iterator

import pypdfium2 as pdfium

_pdfium_lock = RLock()


@contextmanager
def open_pdf_page(source: Any, page_index: int) -> Iterator[Any]:
    """Own a page under the lock; do not close a caller-owned document."""
    with _pdfium_lock:
        owned = not isinstance(source, pdfium.PdfDocument)
        document = pdfium.PdfDocument(source) if owned else source
        try:
            with closing(document[page_index]) as page:
                yield page
        finally:
            if owned:
                document.close()


def render_pdf_page(page: Any, *, scale: float, **options: Any) -> Any:
    """Copy the rendered pixels while the caller still holds the page lock."""
    with closing(page.render(scale=scale, **options)) as bitmap:
        return bitmap.to_pil().convert("RGB")
