"""Apple Vision OCR for images embedded in books (macOS only).

Some EPUBs carry text only as pictures: code listings rendered into figures
(e.g. the before/after sketches in Refactoring), screenshots, tables. OCR makes
that text searchable. Results are cached on disk by image content hash, so
re-ingesting a book does not run Vision again.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Below this size an image is a spacer, bullet or rule, not content.
_MIN_WIDTH = 64
_MIN_HEIGHT = 32
_CACHE_VERSION = 1


@dataclass(frozen=True)
class _Line:
    text: str
    top: float
    left: float
    height: float


class ImageOcr:
    """OCR image bytes with Apple Vision, caching results by sha256."""

    def __init__(self, cache_dir: Path, languages: tuple[str, ...] = ("en-US",)):
        self._cache_dir = cache_dir
        self._languages = list(languages)

    @staticmethod
    def is_available() -> bool:
        try:
            import Quartz  # noqa: F401
            import Vision  # noqa: F401
        except ImportError:
            return False
        return True

    def text_for(self, data: bytes) -> str:
        """Return recognized text for an image ("" for decorative/no text)."""
        digest = hashlib.sha256(data).hexdigest()
        cache_path = self._cache_dir / digest[:2] / f"{digest}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("version") == _CACHE_VERSION:
                return cached["text"]

        text = self._recognize(data)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"version": _CACHE_VERSION, "text": text}, ensure_ascii=False),
            encoding="utf-8",
        )
        return text

    def _recognize(self, data: bytes) -> str:
        import Quartz
        import Vision
        from Foundation import NSData

        source = Quartz.CGImageSourceCreateWithData(
            NSData.dataWithBytes_length_(data, len(data)), None
        )
        if source is None or Quartz.CGImageSourceGetCount(source) == 0:
            return ""
        image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
        if image is None:
            return ""
        if Quartz.CGImageGetWidth(image) < _MIN_WIDTH or Quartz.CGImageGetHeight(image) < _MIN_HEIGHT:
            return ""

        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(self._languages)
        # Language correction "fixes" identifiers and punctuation in code.
        request.setUsesLanguageCorrection_(False)

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
        success, error = handler.performRequests_error_([request], None)
        if not success:
            logger.warning("Vision OCR failed: %s", error)
            return ""

        lines: list[_Line] = []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            text = str(candidates[0].string()).rstrip()
            if not text.strip():
                continue
            box = observation.boundingBox()  # normalized, origin bottom-left
            lines.append(_Line(
                text=text,
                top=box.origin.y + box.size.height,
                left=box.origin.x,
                height=box.size.height,
            ))
        return _layout(lines)


def _layout(lines: list[_Line]) -> str:
    """Join OCR lines in reading order, merging pieces that share a row.

    Indentation is not reconstructed: the chunker strips leading whitespace
    from every line anyway.
    """
    if not lines:
        return ""

    lines = sorted(lines, key=lambda line: (-line.top, line.left))
    rows: list[list[_Line]] = []
    for line in lines:
        if rows and abs(rows[-1][0].top - line.top) < rows[-1][0].height * 0.5:
            rows[-1].append(line)
        else:
            rows.append([line])

    return "\n".join(
        " ".join(line.text for line in sorted(row, key=lambda line: line.left))
        for row in rows
    )
