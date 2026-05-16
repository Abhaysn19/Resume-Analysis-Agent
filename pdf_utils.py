"""
One job: turn the bytes of a PDF file into a single string of text.

pypdf reads PDFs page-by-page. Some pages return None (e.g. image-only pages),
so we coalesce to an empty string before joining.
"""

from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(file_bytes: bytes) -> str:
    # PdfReader needs a file-like object. BytesIO wraps raw bytes for that.
    reader = PdfReader(BytesIO(file_bytes))

    pages_text: list[str] = []
    for page in reader.pages:
        pages_text.append(page.extract_text() or "")

    return "\n".join(pages_text).strip()
