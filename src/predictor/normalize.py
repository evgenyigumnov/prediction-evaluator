"""Small deterministic normalization helpers used by the pipeline."""

from __future__ import annotations

import calendar
import hashlib
import html
import re
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_date(value: object) -> tuple[str | None, str]:
    """Return a reduced-precision ISO date and its precision label."""
    if value is None:
        return None, "unknown"
    raw = html.unescape(str(value)).strip()
    if not raw:
        return None, "unknown"
    if re.fullmatch(r"\d{4}", raw):
        return raw, "year"
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        try:
            datetime.strptime(raw, "%Y-%m")
            return raw, "month"
        except ValueError:
            return None, "unknown"
    iso = raw.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso).date().isoformat(), "day"
    except ValueError:
        pass
    for fmt in ("%Y/%m/%d", "%d.%m.%Y", "%d/%m/%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat(), "day"
        except ValueError:
            continue
    # RFC 2822 dates are common in feeds and email-like metadata.
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(raw).date().isoformat(), "day"
    except (TypeError, ValueError, OverflowError):
        return None, "unknown"


def calendar_years_before(as_of: date, years: int) -> date:
    year = as_of.year - years
    day = min(as_of.day, calendar.monthrange(year, as_of.month)[1])
    return date(year, as_of.month, day)


def date_overlaps_window(value: str | None, start: date, end: date) -> bool:
    if not value:
        return True
    try:
        if len(value) == 4:
            year = int(value)
            first, last = date(year, 1, 1), date(year, 12, 31)
            return start <= first and last <= end
        if len(value) == 7:
            year, month = map(int, value.split("-"))
            first = date(year, month, 1)
            last = date(year, month, calendar.monthrange(year, month)[1])
            return start <= first and last <= end
        day = date.fromisoformat(value)
        return start <= day <= end
    except (TypeError, ValueError):
        return True


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        raise ValueError("Only absolute http and https URLs are supported")
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_KEYS
    ]
    path = parts.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query, doseq=True), ""))


def clean_text(value: str) -> str:
    value = html.unescape(value).replace("\x00", " ")
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[\t\u00a0 ]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def comparable_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_slug(value: str, limit: int = 56) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return (value or "person")[:limit].strip("-")


def markdown_cell(value: object) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def safe_path_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:100] or "item"


def exact_quote_in_text(quote: str, source_text: str) -> bool:
    """Compare citations after whitespace normalization without dropping punctuation."""
    return find_quote_span(quote, source_text) is not None


def find_quote_span(quote: str, source_text: str, start: int = 0) -> tuple[int, int] | None:
    parts = re.split(r"\s+", quote.strip())
    if not parts or not any(parts):
        return None
    pattern = r"\s+".join(re.escape(part) for part in parts if part)
    match = re.search(pattern, source_text[start:])
    return (start + match.start(), start + match.end()) if match else None


def token_set(value: str) -> set[str]:
    return {token for token in comparable_text(value).split() if len(token) > 2}


def jaccard(left: str, right: str) -> float:
    a, b = token_set(left), token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def relative_to_cwd(path: str) -> Path:
    result = Path(path).expanduser()
    return result if result.is_absolute() else Path.cwd() / result
