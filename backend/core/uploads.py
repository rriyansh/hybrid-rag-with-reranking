"""Validate and stage PDFs for local indexing."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

MAX_PDF_BYTES = 20 * 1024 * 1024


class UploadError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@contextmanager
def staged_pdf(filename: str, stream: BinaryIO):
    name = filename.strip()
    if (
        not name.lower().endswith(".pdf")
        or len(name.encode("utf-8")) > 200
        or any(char in name for char in "/\\:")
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
    ):
        raise UploadError("Choose a PDF with a valid filename.")
    prefix = stream.read(5)
    if prefix != b"%PDF-":
        raise UploadError("This file does not have a valid PDF header.")
    with TemporaryDirectory(prefix="hybrid-rag-") as directory:
        path = Path(directory) / name
        size = len(prefix)
        with path.open("xb") as out:
            out.write(prefix)
            while chunk := stream.read(64 * 1024):
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise UploadError("PDFs must be 20 MiB or smaller.", 413)
                out.write(chunk)
        yield path
