# src.backend.app.rag.document_parser

from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader

class PageContent(TypedDict):
    page_number: int | None
    text: str


def extract_text(file_path: str | Path) -> list[PageContent]:
    """
    Extract text from a PDF or TXT file.

    PDF: returns one item per page.
    TXT: returns one item for the entire file.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(path))
        pages: list[PageContent] = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if text:
                pages.append({
                    "page_number": page_number,
                    "text": text
                })

        return pages

    if extension == ".txt" or extension == ".md":
        text = path.read_text(encoding="utf-8").strip()

        if not text:
            return []

        return [{
            "page_number": None,
            "text": text
        }]

    else:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Only PDF, TXT and MD are supported."
        )