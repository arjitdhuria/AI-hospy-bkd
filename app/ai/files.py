"""File processing & OCR pipeline (project plan, Section 6.4).

1  validation  - MIME type from magic bytes (not the extension or the browser's header), 5 MB cap,
                 TXT / PDF / JPEG allow-list, extension must agree with the content
2a TXT         - UTF-8 decode, strip control characters, normalise whitespace
2b PDF         - text layer via pypdf; scanned pages (no text layer) go to OCR
2c JPEG        - OpenCV grayscale + Otsu threshold, then Tesseract OCR
(3 PII masking and 4 hand-off happen in the assistant service.)
If Tesseract is not installed, OCR falls back to the configured vision LLM, if any.
"""
from __future__ import annotations

import io
import logging
import re
import shutil
import unicodedata
from dataclasses import dataclass, field

log = logging.getLogger("aihealth.files")

MAX_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 15
MAX_TEXT_CHARS = 40_000
ALLOWED = {"txt": "text/plain", "pdf": "application/pdf", "jpeg": "image/jpeg"}
EXTENSIONS = {".txt": "txt", ".pdf": "pdf", ".jpg": "jpeg", ".jpeg": "jpeg"}


class FileRejected(ValueError):
    """Raised for files that fail validation; the message is safe to show to the patient."""


@dataclass
class Extracted:
    kind: str                     # txt | pdf | jpeg
    text: str
    method: str                   # text | pdf-text | ocr-tesseract | ocr-llm | none
    pages: int = 1
    warnings: list[str] = field(default_factory=list)


def sniff(data: bytes) -> str | None:
    """Detect the real file type from its first bytes."""
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if _looks_like_text(data):
        return "txt"
    return None


def _looks_like_text(data: bytes) -> bool:
    sample = data[:8192]
    if not sample or b"\x00" in sample:
        return False
    try:
        decoded = sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        # a multi-byte character may be cut at the end of the sample
        if exc.start < len(sample) - 4:
            return False
        decoded = sample[:exc.start].decode("utf-8", errors="ignore")
    printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded)
    return printable / max(1, len(decoded)) > 0.95


def validate(filename: str, data: bytes) -> str:
    """Returns the detected kind or raises FileRejected."""
    if not data:
        raise FileRejected("The file is empty.")
    if len(data) > MAX_BYTES:
        raise FileRejected("The file is larger than 5 MB. Please upload a smaller file.")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    claimed = EXTENSIONS.get(ext)
    if claimed is None:
        raise FileRejected("Only TXT, PDF and JPEG files are accepted.")
    actual = sniff(data)
    if actual is None:
        raise FileRejected("This file type is not supported. Only TXT, PDF and JPEG files are accepted.")
    if actual != claimed:
        raise FileRejected("The file content does not match its extension. Please upload the original file.")
    return actual


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch if (ch.isprintable() or ch in "\n\t") else " " for ch in text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()[:MAX_TEXT_CHARS]


# ------------------------------------------------------------------ OCR
def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    if shutil.which("tesseract"):
        return True
    # Windows default install location
    import os
    win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(win):
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = win
        return True
    return False


def _ocr_languages() -> str:
    import pytesseract
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception:
        langs = {"eng"}
    chosen = [lang for lang in ("eng", "hin", "pan") if lang in langs]
    return "+".join(chosen) or "eng"


def preprocess_image(data: bytes):
    """OpenCV: decode -> grayscale -> upscale small images -> denoise -> Otsu threshold."""
    import cv2
    import numpy as np
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise FileRejected("The image could not be read. Please upload a clear JPEG photo.")
    h, w = img.shape[:2]
    if h * w > 40_000_000:
        raise FileRejected("The image resolution is too large.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if w < 1200:
        scale = 1200 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_image_bytes(data: bytes) -> str:
    import pytesseract
    binary = preprocess_image(data)
    return pytesseract.image_to_string(binary, lang=_ocr_languages(), config="--psm 6")


# ------------------------------------------------------------------ extraction
def extract(filename: str, data: bytes, vision_ocr=None) -> Extracted:
    """vision_ocr: optional callable(bytes, mime) -> str used when Tesseract is not installed."""
    kind = validate(filename, data)
    if kind == "txt":
        text = data.decode("utf-8-sig", errors="replace")
        return Extracted("txt", clean_text(text), "text")
    if kind == "jpeg":
        return _extract_image(data, vision_ocr)
    return _extract_pdf(data, vision_ocr)


def _extract_image(data: bytes, vision_ocr) -> Extracted:
    if tesseract_available():
        text = clean_text(ocr_image_bytes(data))
        out = Extracted("jpeg", text, "ocr-tesseract")
        if len(text) < 20:
            out.warnings.append("Very little text was found. Try a sharper, well-lit photo.")
        return out
    preprocess_image(data)  # still validates the image
    if vision_ocr is not None:
        text = vision_ocr(data, "image/jpeg") or ""
        return Extracted("jpeg", clean_text(text), "ocr-llm")
    return Extracted("jpeg", "", "none", warnings=[
        "OCR is not available on this server (Tesseract is not installed), so text could not be read from the image."])


def _extract_pdf(data: bytes, vision_ocr) -> Extracted:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise FileRejected("This PDF is password protected. Please upload an unlocked copy.")
        pages = reader.pages[:MAX_PDF_PAGES]
        texts = [_page_text(p) for p in pages]
    except FileRejected:
        raise
    except Exception as exc:
        log.warning("PDF parse failed: %s", exc)
        raise FileRejected("The PDF could not be read. It may be damaged.")
    warnings = []
    if len(reader.pages) > MAX_PDF_PAGES:
        warnings.append(f"Only the first {MAX_PDF_PAGES} pages were read.")
    text = clean_text("\n\n".join(texts))
    if len(text) >= 40:
        return Extracted("pdf", text, "pdf-text", len(pages), warnings)

    # Scanned PDF: OCR the page images.
    ocr_texts, method = [], "none"
    for page in pages:
        try:
            images = list(page.images)
        except Exception:
            images = []
        for image in images[:3]:
            try:
                img_bytes = _to_jpeg(image.data)
                if tesseract_available():
                    ocr_texts.append(ocr_image_bytes(img_bytes))
                    method = "ocr-tesseract"
                elif vision_ocr is not None:
                    ocr_texts.append(vision_ocr(img_bytes, "image/jpeg") or "")
                    method = "ocr-llm"
            except FileRejected:
                continue
            except Exception as exc:
                log.warning("OCR of PDF image failed: %s", exc)
    text = clean_text("\n\n".join(ocr_texts))
    if not text:
        warnings.append("No readable text was found in this PDF." if method != "none" else
                        "This looks like a scanned PDF and OCR is not available on this server.")
    return Extracted("pdf", text, method if text else "none", len(pages), warnings)


def _page_text(page) -> str:
    """Layout mode keeps table rows ("Haemoglobin   9.2   g/dL") on one line; fall back to plain mode."""
    try:
        text = page.extract_text(extraction_mode="layout") or ""
        if text.strip():
            return text
    except Exception:
        pass
    return page.extract_text() or ""


def _to_jpeg(raw: bytes) -> bytes:
    """Embedded PDF images may be PNG/JPEG/raw; normalise to JPEG bytes for OCR."""
    if raw[:3] == b"\xff\xd8\xff":
        return raw
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=92)
        return buf.getvalue()
