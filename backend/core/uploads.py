"""Validate and stage PDFs for local indexing."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Union

MAX_PDF_BYTES = 20 * 1024 * 1024
CHUNK_BYTES = 64 * 1024


class StagedPDF(os.PathLike):
    """Path-compatible staged file carrying its streaming SHA-256 digest."""

    def __init__(self, path: Path, sha256: str, size: int):
        self.path = path
        self.sha256 = sha256
        self.size = size

    @property
    def name(self) -> str:
        return self.path.name

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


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
        digest = hashlib.sha256()
        digest.update(prefix)
        size = len(prefix)
        with path.open("xb") as out:
            out.write(prefix)
            while chunk := stream.read(CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_PDF_BYTES:
                    raise UploadError("PDFs must be 20 MiB or smaller.", 413)
                digest.update(chunk)
                out.write(chunk)
        yield StagedPDF(path=path, sha256=digest.hexdigest(), size=size)
