"""Validate and stage PDFs and images for local indexing."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Union

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PDF_BYTES = MAX_UPLOAD_BYTES
CHUNK_BYTES = 64 * 1024

PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | IMAGE_EXTENSIONS


class StagedUpload(os.PathLike):
    """Path-compatible staged file carrying its kind and streaming SHA-256 digest."""

    def __init__(self, path: Path, sha256: str, size: int, kind: str = "pdf"):
        self.path = path
        self.sha256 = sha256
        self.size = size
        self.kind = kind

    @property
    def name(self) -> str:
        return self.path.name

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)


StagedPDF = StagedUpload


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


def _validate_filename(filename: str, allowed_extensions: set[str], label: str) -> tuple[str, str]:
    name = filename.strip()
    ext = Path(name).suffix.lower()
    if (
        ext not in allowed_extensions
        or len(name.encode("utf-8")) > 200
        or any(char in name for char in "/\\:")
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
    ):
        raise UploadError(f"Choose a {label} with a valid filename.")
    return name, ext


def _validate_magic_header(ext: str, stream: BinaryIO) -> tuple[bytes, str]:
    if ext == ".pdf":
        prefix = stream.read(5)
        if prefix != b"%PDF-":
            raise UploadError("This file does not have a valid PDF header.")
        return prefix, "pdf"
    if ext in {".jpg", ".jpeg"}:
        prefix = stream.read(3)
        if prefix != b"\xff\xd8\xff":
            raise UploadError("This file does not have a valid JPEG header.")
        return prefix, "image"
    if ext == ".png":
        prefix = stream.read(8)
        if prefix != b"\x89PNG\r\n\x1a\n":
            raise UploadError("This file does not have a valid PNG header.")
        return prefix, "image"
    raise UploadError("Unsupported file type.")


@contextmanager
def _stage_validated(filename: str, stream: BinaryIO, allowed_extensions: set[str], label: str):
    name, ext = _validate_filename(filename, allowed_extensions, label)
    prefix, kind = _validate_magic_header(ext, stream)
    with TemporaryDirectory(prefix="hybrid-rag-") as directory:
        path = Path(directory) / name
        digest = hashlib.sha256()
        digest.update(prefix)
        size = len(prefix)
        with path.open("xb") as out:
            out.write(prefix)
            while chunk := stream.read(CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise UploadError("Files must be 20 MiB or smaller.", 413)
                digest.update(chunk)
                out.write(chunk)
        yield StagedUpload(path=path, sha256=digest.hexdigest(), size=size, kind=kind)


@contextmanager
def staged_pdf(filename: str, stream: BinaryIO):
    with _stage_validated(filename, stream, PDF_EXTENSIONS, "PDF") as staged:
        yield staged


@contextmanager
def staged_upload(filename: str, stream: BinaryIO):
    with _stage_validated(filename, stream, SUPPORTED_EXTENSIONS, "PDF, JPG, or PNG file") as staged:
        yield staged
