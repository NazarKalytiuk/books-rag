"""Resumable download manager for book files (EPUB, PDF and friends).

Files are streamed into ``<name>.part`` next to the final target, resumed with
HTTP Range requests, retried with exponential backoff, and only renamed to the
final name after the byte count and file signature check out.  Queue state is
persisted as JSON so an interrupted run can be picked up again with
``rag download --retry-failed``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Iterable, Mapping

import requests

from . import config

CHUNK_SIZE = 1024 * 1024
# APFS allows 255 bytes per name; leave room for ".part" (5) and " (2)" (4)
# while keeping Anna's Archive names intact (the existing library uses ~220).
MAX_FILENAME_BYTES = 230
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

BOOK_EXTENSIONS = {
    ".pdf",
    ".epub",
    ".mobi",
    ".azw",
    ".azw3",
    ".djvu",
    ".fb2",
    ".cbz",
    ".zip",
}

CONTENT_TYPE_EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/epub+zip": ".epub",
    "application/x-mobipocket-ebook": ".mobi",
    "application/vnd.amazon.ebook": ".azw3",
    "application/x-djvu": ".djvu",
    "application/zip": ".zip",
}

HTML_RESPONSE_MESSAGE = (
    "server returned an HTML page instead of the book file — the link is "
    "probably a landing/captcha page or the download token expired; refresh "
    "the link in the browser (or pass --cookie / --cookie-file)"
)

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_CONTENT_RANGE_START = re.compile(r"bytes\s+(\d+)-", re.I)
_CONTENT_RANGE_TOTAL = re.compile(r"/\s*(\d+)\s*$")
_CD_UTF8_FILENAME = re.compile(r"filename\*\s*=\s*(?:utf-8|UTF-8)''([^;]+)", re.I)
_CD_FILENAME = re.compile(r'filename\s*=\s*"?([^";]+)"?', re.I)


class DownloadError(Exception):
    """Base class for download failures."""


class RetryableDownloadError(DownloadError):
    """A transient failure; the download can be resumed."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class PermanentDownloadError(DownloadError):
    """A failure that will not go away by retrying (404, HTML page, bad file)."""


@dataclass(frozen=True)
class DownloadSource:
    """A URL to download, optionally with an explicit file name."""

    url: str
    name: str | None = None


@dataclass
class DownloadItem:
    """Mutable state of one download, passed to the event callback."""

    url: str
    name: str
    target: Path
    status: str = "pending"
    total_bytes: int | None = None
    downloaded_bytes: int = 0
    attempts: int = 0
    error: str | None = None


@dataclass
class DownloadEvent:
    """Progress/lifecycle event emitted while the queue runs.

    ``kind`` is one of: queued, start, progress, retry, done, skipped, failed.
    """

    kind: str
    item: DownloadItem
    message: str = ""
    downloaded: int = 0
    total: int | None = None
    speed: float = 0.0
    wait: float = 0.0


EventCallback = Callable[[DownloadEvent], None]


# ---------------------------------------------------------------------------
# File names
# ---------------------------------------------------------------------------


def format_bytes(size: float | None) -> str:
    """Human-readable byte count, e.g. ``6.6 MB``."""
    if size is None:
        return "?"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _truncate_filename(name: str, limit: int = MAX_FILENAME_BYTES) -> str:
    """Trim a UTF-8 file name to ``limit`` bytes, keeping the extension."""
    if len(name.encode("utf-8")) <= limit:
        return name
    stem, ext = os.path.splitext(name)
    ext_bytes = ext.encode("utf-8")
    if len(ext_bytes) >= limit:
        stem, ext, ext_bytes = "", "", b""
    budget = limit - len(ext_bytes)
    stem = stem.encode("utf-8")[:budget].decode("utf-8", "ignore").rstrip(" .-_")
    if not stem:
        stem = "book"
    return stem + ext


def sanitize_filename(name: str) -> str:
    """Make a URL/metadata file name safe for APFS and readable in Finder."""
    name = unicodedata.normalize("NFC", name).strip()
    name = name.replace(":", "_").replace("/", "-").replace("\\", "-")
    name = _CONTROL_CHARS.sub("", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return _truncate_filename(name)


def filename_from_url(url: str) -> str:
    """Best-effort file name from the last URL path segment.

    The segment is split off *before* percent-decoding: names often contain
    ``%2F`` (e.g. "Pearson %2F Prentice Hall"), and decoding first would turn
    it into a path separator and silently drop the title.
    """
    path = urllib.parse.urlsplit(url).path
    segment = path.rstrip("/").rsplit("/", 1)[-1]
    name = sanitize_filename(urllib.parse.unquote(segment))
    return name or "book"


def short_book_name(filename: str) -> str:
    """Shorten Anna's Archive names to ``Title -- Author.ext``.

    Anna's Archive names look like
    ``Title _ Subtitle -- Author -- 2, US, 2024 -- Publisher -- isbn... -- hash -- Anna's Archive.pdf``.
    Names that do not follow that pattern are returned unchanged.
    """
    if " -- " not in filename:
        return filename
    stem, ext = os.path.splitext(filename)
    parts = [part.strip() for part in stem.split(" -- ") if part.strip()]
    if not parts:
        return filename
    title = re.sub(r"\s+_\s+", ": ", parts[0]).strip(" .-_")
    author = ""
    if len(parts) > 1:
        candidate = re.sub(r"\s*\[[^\]]*\]\s*", " ", parts[1]).strip(" .,;")
        if candidate and not candidate.lower().startswith(("isbn", "anna", "@")):
            author = candidate
    stem = f"{title} -- {author}" if author else title
    return _truncate_filename(f"{stem or 'book'}{ext}")


def _has_known_extension(name: str) -> bool:
    return Path(name).suffix.lower() in BOOK_EXTENSIONS


def _part_path(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _retarget(target: Path, new_name: str) -> Path:
    """Rename an in-flight target; migrate an existing ``.part`` file with it."""
    new_name = sanitize_filename(new_name)
    if not new_name:
        return target
    new_target = target.with_name(new_name)
    if new_target == target:
        return target
    old_part, new_part = _part_path(target), _part_path(new_target)
    if old_part.exists() and not new_part.exists():
        new_part.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old_part, new_part)
    return new_target


def _filename_from_disposition(value: str) -> str | None:
    if not value:
        return None
    match = _CD_UTF8_FILENAME.search(value)
    if match:
        return sanitize_filename(urllib.parse.unquote(match.group(1).strip().strip('"')))
    match = _CD_FILENAME.search(value)
    if match:
        return sanitize_filename(urllib.parse.unquote(match.group(1).strip()))
    return None


def _extension_from_content_type(value: str) -> str | None:
    ctype = value.split(";")[0].strip().lower()
    return CONTENT_TYPE_EXTENSIONS.get(ctype)


def _name_from_response(response: requests.Response, fallback: str) -> str | None:
    """A better name for URLs that carry no usable extension."""
    from_disposition = _filename_from_disposition(
        response.headers.get("Content-Disposition", "")
    )
    if from_disposition and _has_known_extension(from_disposition):
        return from_disposition
    ext = _extension_from_content_type(response.headers.get("Content-Type", ""))
    if ext and not Path(fallback).suffix:
        return sanitize_filename(fallback + ext)
    return None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class DownloadState:
    """JSON-backed queue state, safe to update from worker threads."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.items: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            backup = Path(str(self.path) + ".corrupt")
            try:
                self.path.replace(backup)
            except OSError:
                pass
            return
        items = payload.get("items") if isinstance(payload, dict) else None
        if isinstance(items, dict):
            self.items = {
                url: entry for url, entry in items.items() if isinstance(entry, dict)
            }

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "items": self.items}
        # Unique temp name: several `rag download` processes may coexist (and
        # one may be shutting down), a fixed .tmp name makes os.replace race.
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def entry(self, url: str) -> dict | None:
        with self._lock:
            entry = self.items.get(url)
            return dict(entry) if entry else None

    def update(self, url: str, **fields) -> dict:
        with self._lock:
            entry = self.items.setdefault(url, {"url": url})
            for key, value in fields.items():
                entry[key] = str(value) if isinstance(value, Path) else value
            entry["updated_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            self._save_locked()
            return dict(entry)

    def urls_with_status(self, *statuses: str) -> list[str]:
        with self._lock:
            return [
                url
                for url, entry in self.items.items()
                if entry.get("status") in statuses
            ]

    def interrupt_active(self) -> None:
        """Mark half-finished entries as failed so --retry-failed picks them up."""
        with self._lock:
            changed = False
            for entry in self.items.values():
                if entry.get("status") == "downloading":
                    entry["status"] = "failed"
                    entry["error"] = "interrupted"
                    changed = True
            if changed:
                self._save_locked()


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _int_header(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _content_range_start(value: str | None) -> int | None:
    if not value:
        return None
    match = _CONTENT_RANGE_START.search(value)
    return int(match.group(1)) if match else None


def _content_range_total(value: str | None) -> int | None:
    if not value:
        return None
    match = _CONTENT_RANGE_TOTAL.search(value)
    return int(match.group(1)) if match else None


def _retry_after(headers: Mapping[str, str]) -> float | None:
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, min(float(value), 120.0))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, min((when - datetime.now(timezone.utc)).total_seconds(), 120.0))


def _looks_like_html(head: bytes) -> bool:
    stripped = head[:2048].lstrip().lower()
    return stripped.startswith(
        (b"<!doctype html", b"<html", b"<head", b"<?xml", b"<body")
    )


def _sniff_extension(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            head = fh.read(1024)
    except OSError:
        return None
    if head.startswith(b"%PDF"):
        return ".pdf"
    if head.startswith(b"PK\x03\x04"):
        return ".zip"
    return None


def validate_download(path: Path, target: Path, *, size: int | None = None) -> None:
    """Reject empty, HTML and wrong-signature files before they get a real name."""
    size = path.stat().st_size if size is None else size
    if size == 0:
        raise RetryableDownloadError("server returned an empty file")
    with path.open("rb") as fh:
        head = fh.read(8192)
    if _looks_like_html(head):
        raise PermanentDownloadError(HTML_RESPONSE_MESSAGE)
    suffix = target.suffix.lower()
    if suffix == ".pdf":
        if not head.lstrip().startswith(b"%PDF"):
            raise PermanentDownloadError(
                "downloaded file is not a valid PDF (missing %PDF signature)"
            )
    elif suffix in {".epub", ".zip", ".cbz"}:
        if not head.startswith(b"PK"):
            raise PermanentDownloadError(
                "downloaded file is not a valid EPUB/ZIP archive"
            )


def _response_error_detail(response: requests.Response) -> str:
    """Short text from an error response (e.g. Anna's "Link expired")."""
    ctype = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if ctype and not (ctype.startswith("text/") or "html" in ctype):
        return ""
    try:
        text = response.text
    except requests.RequestException:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:200]


def _describe_error(exc: BaseException) -> str:
    if isinstance(exc, requests.Timeout):
        return "request timed out"
    if isinstance(exc, requests.ConnectionError):
        return f"connection error: {exc}"
    text = str(exc).strip()
    return text or exc.__class__.__name__


def parse_cookie_string(value: str) -> dict[str, str]:
    """Turn ``a=1; b=2`` into a cookie mapping."""
    cookies: dict[str, str] = {}
    for part in value.split(";"):
        if "=" not in part:
            continue
        name, cookie_value = part.split("=", 1)
        if name.strip():
            cookies[name.strip()] = cookie_value.strip()
    return cookies


def load_netscape_cookies(path: Path) -> dict[str, str]:
    """Read a browser-exported Netscape ``cookies.txt`` file."""
    from http.cookiejar import MozillaCookieJar

    jar = MozillaCookieJar(str(path))
    jar.load(ignore_discard=True, ignore_expires=True)
    return {cookie.name: cookie.value for cookie in jar}


def parse_sources_file(path: Path) -> list[DownloadSource]:
    """Read a queue file: one URL per line, or ``name.ext | URL``."""
    sources: list[DownloadSource] = []
    for lineno, raw in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name: str | None = None
        if line.startswith(("http://", "https://")):
            url = line
        else:
            if " | " in line:
                candidate_name, candidate_url = line.rsplit(" | ", 1)
            elif "|" in line:
                candidate_name, candidate_url = line.rsplit("|", 1)
            else:
                raise ValueError(
                    f"{path}:{lineno}: expected a URL or 'name.ext | URL'"
                )
            candidate_name = candidate_name.strip()
            candidate_url = candidate_url.strip()
            if not candidate_url.startswith(("http://", "https://")):
                raise ValueError(f"{path}:{lineno}: not an http(s) URL: {candidate_url}")
            name = candidate_name or None
            url = candidate_url
        sources.append(DownloadSource(url=url, name=name))
    return sources


# ---------------------------------------------------------------------------
# Download engine
# ---------------------------------------------------------------------------


@dataclass
class _Context:
    books_dir: Path
    state: DownloadState
    retries: int
    timeout: float
    overwrite: bool
    short_names: bool
    headers: dict[str, str]
    cookies: dict[str, str]
    on_event: EventCallback | None = None
    claimed: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, kind: str, item: DownloadItem, **kwargs) -> None:
        if self.on_event is None:
            return
        self.on_event(DownloadEvent(kind=kind, item=item, **kwargs))

    def resolve_target(self, source: DownloadSource) -> Path:
        name = source.name
        if not name:
            prior = self.state.entry(source.url) or {}
            name = prior.get("name") or ""
        if not name:
            name = filename_from_url(source.url)
        if source.name and not Path(name).suffix:
            name += Path(filename_from_url(source.url)).suffix
        if self.short_names:
            name = short_book_name(name)
        name = sanitize_filename(name) or "book"
        return self._claim(self.books_dir / name)

    def _claim(self, target: Path) -> Path:
        with self.lock:
            if str(target) not in self.claimed:
                self.claimed.add(str(target))
                return target
            stem, ext = os.path.splitext(target.name)
            counter = 2
            while True:
                candidate = target.with_name(f"{stem} ({counter}){ext}")
                if (
                    str(candidate) not in self.claimed
                    and not candidate.exists()
                ):
                    self.claimed.add(str(candidate))
                    return candidate
                counter += 1


def _file_looks_complete(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        validate_download(path, path)
    except (DownloadError, OSError):
        return False
    return True


def _attempt(session: requests.Session, item: DownloadItem, ctx: _Context) -> int:
    """One HTTP attempt; resumes ``.part`` and returns the final file size."""
    target = item.target
    part = _part_path(target)
    offset = part.stat().st_size if part.exists() else 0

    headers = dict(ctx.headers)
    if offset:
        headers["Range"] = f"bytes={offset}-"

    response = session.get(
        item.url,
        headers=headers,
        stream=True,
        timeout=(15, ctx.timeout),
        allow_redirects=True,
    )

    with response:
        status = response.status_code

        if not _has_known_extension(target.name):
            better = _name_from_response(response, target.name)
            if better:
                target = _retarget(target, better)
                part = _part_path(target)
                offset = part.stat().st_size if part.exists() else 0
                item.target = target
                item.name = target.name
                ctx.state.update(item.url, target=target, name=target.name)

        if status == 416:
            total = _content_range_total(response.headers.get("Content-Range"))
            if total is not None and offset == total:
                item.total_bytes = total
                validate_download(part, target, size=offset)
                os.replace(part, target)
                return total
            part.unlink(missing_ok=True)
            raise RetryableDownloadError(
                "server rejected the resume offset; restarting from scratch"
            )

        if status in (408, 425, 429) or status >= 500:
            retry_after = _retry_after(response.headers)
            if retry_after is None and status == 429:
                # The host rate-limits concurrent downloads without sending
                # Retry-After; short exponential backoff just burns attempts.
                retry_after = 15.0
            raise RetryableDownloadError(
                f"HTTP {status} {response.reason or ''}".strip(),
                retry_after=retry_after,
            )
        if status >= 400:
            message = f"HTTP {status} {response.reason or ''}".strip()
            detail = _response_error_detail(response)
            if detail:
                message = f"{message} — {detail}"
            raise PermanentDownloadError(message)
        if status not in (200, 206):
            raise PermanentDownloadError(f"unexpected HTTP {status} response")

        content_type = response.headers.get("Content-Type", "")
        if content_type.split(";")[0].strip().lower() in {
            "text/html",
            "application/xhtml+xml",
        }:
            raise PermanentDownloadError(HTML_RESPONSE_MESSAGE)

        if status == 206:
            content_range = response.headers.get("Content-Range")
            start = _content_range_start(content_range)
            if start is not None and start != offset:
                part.unlink(missing_ok=True)
                raise RetryableDownloadError(
                    "server returned a different byte range than requested; "
                    "restarting from scratch"
                )
            total = _content_range_total(content_range)
            if total is None:
                length = _int_header(response.headers.get("Content-Length"))
                total = offset + length if length is not None else None
        else:
            total = _int_header(response.headers.get("Content-Length"))
            if offset:
                # The server ignored Range and is resending the whole file.
                part.unlink(missing_ok=True)
                offset = 0

        if total is not None:
            item.total_bytes = total

        part.parent.mkdir(parents=True, exist_ok=True)
        done = offset
        started = time.monotonic()
        last_emit = 0.0
        with part.open("ab" if offset else "wb") as fh:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_emit >= 0.2:
                    ctx.emit(
                        "progress",
                        item,
                        downloaded=done,
                        total=total,
                        speed=(done - offset) / max(now - started, 1e-9),
                    )
                    last_emit = now
            fh.flush()
            os.fsync(fh.fileno())

        elapsed = max(time.monotonic() - started, 1e-9)
        ctx.emit(
            "progress",
            item,
            downloaded=done,
            total=total,
            speed=(done - offset) / elapsed,
        )

        if total is not None and done < total:
            raise RetryableDownloadError(
                f"incomplete download: {format_bytes(done)} of {format_bytes(total)}"
            )

        if not _has_known_extension(target.name):
            detected = _sniff_extension(part)
            if detected:
                target = _retarget(target, target.name + detected)
                part = _part_path(target)
                item.target = target
                item.name = target.name
                ctx.state.update(item.url, target=target, name=target.name)

        size = part.stat().st_size
        validate_download(part, target, size=size)
        os.replace(part, target)
        return size


def _finish_failure(
    item: DownloadItem, ctx: _Context, error: str
) -> DownloadItem:
    item.status = "failed"
    item.error = error
    part = _part_path(item.target)
    if part.exists():
        item.downloaded_bytes = part.stat().st_size
    ctx.state.update(
        item.url,
        status="failed",
        error=error,
        target=item.target,
        name=item.name,
        attempts=item.attempts,
        downloaded_bytes=item.downloaded_bytes,
        total_bytes=item.total_bytes,
    )
    ctx.emit("failed", item, message=error)
    return item


def _download_one(source: DownloadSource, ctx: _Context) -> DownloadItem:
    target = ctx.resolve_target(source)
    item = DownloadItem(url=source.url, name=target.name, target=target)

    prior = ctx.state.entry(source.url) or {}
    if prior.get("attempts"):
        item.attempts = int(prior["attempts"])

    if target.exists() and not ctx.overwrite:
        if _file_looks_complete(target):
            size = target.stat().st_size
            item.status = "skipped"
            item.total_bytes = item.downloaded_bytes = size
            ctx.state.update(
                item.url,
                status="skipped",
                target=target,
                name=item.name,
                total_bytes=size,
                downloaded_bytes=size,
                error=None,
            )
            ctx.emit("skipped", item, message="already exists", downloaded=size, total=size)
            return item

    ctx.state.update(
        item.url,
        status="pending",
        target=target,
        name=item.name,
        error=None,
    )

    last_error = "download failed"
    for attempt in range(1, ctx.retries + 1):
        part = _part_path(item.target)
        resume_from = part.stat().st_size if part.exists() else 0
        item.attempts = attempt
        item.status = "downloading"
        ctx.state.update(
            item.url,
            status="downloading",
            attempts=attempt,
            error=None,
            target=item.target,
            name=item.name,
        )
        ctx.emit(
            "start",
            item,
            downloaded=resume_from,
            total=item.total_bytes,
            message=f"attempt {attempt}/{ctx.retries}" if ctx.retries > 1 else "",
        )

        try:
            with requests.Session() as session:
                session.headers.update(ctx.headers)
                if ctx.cookies:
                    session.cookies.update(ctx.cookies)
                size = _attempt(session, item, ctx)

            item.status = "done"
            item.total_bytes = size
            item.downloaded_bytes = size
            item.error = None
            ctx.state.update(
                item.url,
                status="done",
                target=item.target,
                name=item.name,
                attempts=item.attempts,
                total_bytes=size,
                downloaded_bytes=size,
                error=None,
            )
            ctx.emit("done", item, downloaded=size, total=size)
            return item
        except PermanentDownloadError as exc:
            return _finish_failure(item, ctx, str(exc))
        except (requests.RequestException, RetryableDownloadError, OSError) as exc:
            last_error = _describe_error(exc)
            if attempt >= ctx.retries:
                break
            delay = getattr(exc, "retry_after", None)
            if delay is None:
                delay = min(2 ** (attempt - 1), 30)
            item.error = last_error
            part = _part_path(item.target)
            if part.exists():
                item.downloaded_bytes = part.stat().st_size
            ctx.state.update(
                item.url,
                status="downloading",
                error=f"retrying in {delay:.0f}s: {last_error}",
                downloaded_bytes=item.downloaded_bytes,
            )
            ctx.emit(
                "retry",
                item,
                message=last_error,
                wait=delay,
                downloaded=item.downloaded_bytes,
                total=item.total_bytes,
            )
            time.sleep(delay)

    return _finish_failure(item, ctx, last_error)


def download_books(
    sources: Iterable[DownloadSource | str],
    *,
    books_dir: Path,
    state_path: Path | None = None,
    jobs: int = 3,
    retries: int = 4,
    timeout: float = 60.0,
    overwrite: bool = False,
    short_names: bool = False,
    headers: Mapping[str, str] | None = None,
    cookies: Mapping[str, str] | None = None,
    on_event: EventCallback | None = None,
) -> list[DownloadItem]:
    """Download every source into ``books_dir`` and return per-item results.

    ``sources`` accepts :class:`DownloadSource` objects or plain URL strings.
    Downloads within one call are deduplicated by URL.
    """
    books_dir = Path(books_dir)
    books_dir.mkdir(parents=True, exist_ok=True)
    state = DownloadState(Path(state_path) if state_path else config.DOWNLOADS_STATE_PATH)

    ctx = _Context(
        books_dir=books_dir,
        state=state,
        retries=max(1, retries),
        timeout=timeout,
        overwrite=overwrite,
        short_names=short_names,
        headers={"User-Agent": DEFAULT_USER_AGENT, **dict(headers or {})},
        cookies=dict(cookies or {}),
        on_event=on_event,
    )

    queue: list[DownloadSource] = []
    seen: set[str] = set()
    for source in sources:
        item = source if isinstance(source, DownloadSource) else DownloadSource(url=source)
        if item.url in seen:
            continue
        seen.add(item.url)
        queue.append(item)
    if not queue:
        return []

    results: list[DownloadItem] = []
    executor = ThreadPoolExecutor(
        max_workers=max(1, jobs), thread_name_prefix="book-download"
    )
    futures = {executor.submit(_download_one, source, ctx): source for source in queue}
    try:
        for future in as_completed(futures):
            results.append(future.result())
    except KeyboardInterrupt:
        state.interrupt_active()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    order = {source.url: index for index, source in enumerate(queue)}
    results.sort(key=lambda item: order.get(item.url, 0))
    return results
