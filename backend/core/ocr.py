"""Optional local-only OCR extraction for JPG and PNG uploads."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import platform
import shutil
from typing import Callable, Optional, Union


class LocalOCRError(ValueError):
    """Raised when local OCR is disabled, unavailable, or detects no readable text."""


@dataclass(frozen=True)
class OCRStatus:
    available: bool
    backend: Optional[str]
    detail: str
    cloud_image_upload: bool = False

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "detail": self.detail,
            "cloud_image_upload": self.cloud_image_upload,
        }


def detect_local_ocr() -> OCRStatus:
    if (
        shutil.which("tesseract")
        and importlib.util.find_spec("pytesseract") is not None
        and importlib.util.find_spec("PIL") is not None
    ):
        return OCRStatus(
            available=True,
            backend="tesseract",
            detail="Local Tesseract OCR ready (images stay on this machine).",
        )

    if (
        importlib.util.find_spec("rapidocr_onnxruntime") is not None
        or importlib.util.find_spec("rapidocr") is not None
    ):
        return OCRStatus(
            available=True,
            backend="rapidocr",
            detail="Local RapidOCR ready (images stay on this machine).",
        )

    if (
        platform.system() == "Darwin"
        and importlib.util.find_spec("Vision") is not None
        and importlib.util.find_spec("Quartz") is not None
    ):
        return OCRStatus(
            available=True,
            backend="macos-vision",
            detail="Local Apple Vision OCR ready (images stay on this machine).",
        )

    return OCRStatus(
        available=False,
        backend=None,
        detail=(
            "Local OCR is not installed. Run 'brew install tesseract' and "
            "'pip install pytesseract pillow' (or 'pip install rapidocr-onnxruntime') to index JPG/PNG images."
        ),
    )


def _run_tesseract(image_path: Path) -> str:
    from PIL import Image
    import pytesseract

    with Image.open(image_path) as image:
        return pytesseract.image_to_string(image) or ""


def _run_rapidocr(image_path: Path) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        from rapidocr import RapidOCR

    engine = RapidOCR()
    result, _ = engine(str(image_path))
    if not result:
        return ""
    return "\n".join(row[1] for row in result if len(row) > 1 and row[1])


def _run_macos_vision(image_path: Path) -> str:
    import Quartz
    import Vision

    url = Quartz.CFURLCreateFromFileSystemRepresentation(
        None, str(image_path).encode("utf-8"), len(str(image_path).encode("utf-8")), False
    )
    source = Quartz.CGImageSourceCreateWithURL(url, None)
    if source is None:
        raise LocalOCRError("Could not decode image for local Vision OCR.")
    cg_image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    if cg_image is None:
        raise LocalOCRError("Could not read image frame for local Vision OCR.")

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setUsesLanguageCorrection_(True)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
    ok, _ = handler.performRequests_error_([request], None)
    if not ok:
        raise LocalOCRError("Local macOS Vision OCR could not process this image.")

    lines = []
    for observation in request.results() or []:
        candidates = observation.topCandidates_(1)
        if candidates:
            lines.append(str(candidates[0].string()))
    return "\n".join(lines)


def extract_text_from_image(
    file_path: Union[str, Path],
    enabled: bool = True,
    ocr_fn: Optional[Callable[[str], str]] = None,
) -> tuple[str, str]:
    if not enabled:
        raise LocalOCRError(
            "Local OCR is turned off. Enable Local OCR to index JPG/PNG images locally; "
            "images are never sent to cloud providers."
        )

    image_path = Path(file_path)
    if ocr_fn is not None:
        raw_text = ocr_fn(str(image_path)) or ""
        backend = "custom-local"
    else:
        status = detect_local_ocr()
        if not status.available or not status.backend:
            raise LocalOCRError(status.detail)
        backend = status.backend
        if backend == "tesseract":
            raw_text = _run_tesseract(image_path)
        elif backend == "rapidocr":
            raw_text = _run_rapidocr(image_path)
        elif backend == "macos-vision":
            raw_text = _run_macos_vision(image_path)
        else:
            raise LocalOCRError(status.detail)

    cleaned = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())
    if not cleaned:
        raise LocalOCRError("No readable text was detected in this image via local OCR.")
    return cleaned, backend
  
