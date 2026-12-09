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
    russian_months = {
        "января": 1, "январь": 1, "февраля": 2, "февраль": 2,
        "марта": 3, "март": 3, "апреля": 4, "апрель": 4,
        "мая": 5, "май": 5, "июня": 6, "июнь": 6,
        "июля": 7, "июль": 7, "августа": 8, "август": 8,
        "сентября": 9, "сентябрь": 9, "октября": 10, "октябрь": 10,
        "ноября": 11, "ноябрь": 11, "декабря": 12, "декабрь": 12,
    }
    russian_date = re.fullmatch(
        r"(?:(?P<day>\d{1,2})\s+(?P<month>[А-Яа-яЁё]+)\s+(?P<year>\d{4})|"
        r"(?P<month_first>[А-Яа-яЁё]+)\s+(?P<day_first>\d{1,2}),?\s+(?P<year_first>\d{4}))"
        r"(?:\s*(?:года|г\.?))?",
        raw,
        flags=re.IGNORECASE,
    )
    if russian_date:
        month_word = (russian_date.group("month") or russian_date.group("month_first")).casefold()
        month = russian_months.get(month_word)
        day = int(russian_date.group("day") or russian_date.group("day_first"))
        year = int(russian_date.group("year") or russian_date.group("year_first"))
        if month:
            try:
                return date(year, month, day).isoformat(), "day"
            except ValueError:
                pass
    # RFC 2822 dates are common in feeds and email-like metadata.
    try:
        from email.utils import parsedate_to_datetime

        return parsedate_to_datetime(raw).date().isoformat(), "day"
    except (TypeError, ValueError, OverflowError):
        return None, "unknown"


def date_interval(value: object) -> tuple[date, date] | None:
    """Return the full calendar interval represented by a reduced ISO date."""
    parsed, precision = parse_date(value)
    if not parsed:
        return None
    try:
        if precision == "year":
            year = int(parsed)
            return date(year, 1, 1), date(year, 12, 31)
        if precision == "month":
            year, month = map(int, parsed.split("-"))
            return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        day = date.fromisoformat(parsed)
        return day, day
    except (ValueError, TypeError):
        return None


def is_definitely_before(left: object, right: object) -> bool:
    """True only when every date represented by left precedes every date in right."""
    left_interval = date_interval(left)
    right_interval = date_interval(right)
    return bool(left_interval and right_interval and left_interval[1] < right_interval[0])


def is_not_after(left: object, right: object) -> bool:
    """True only when the full left interval ends on or before the right date."""
    left_interval = date_interval(left)
    right_interval = date_interval(right)
    return bool(left_interval and right_interval and left_interval[1] <= right_interval[0])


def calendar_years_before(as_of: date, years: int) -> date:
    year = as_of.year - years
    day = min(as_of.day, calendar.monthrange(year, as_of.month)[1])
    return date(year, as_of.month, day)


_NUMBER_WORDS = {
    "one": 1, "first": 1, "a": 1, "an": 1,
    "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "один": 1, "одна": 1, "одно": 1, "одного": 1, "одной": 1,
    "два": 2, "две": 2, "двух": 2,
    "три": 3, "трёх": 3, "трех": 3,
    "четыре": 4, "четырёх": 4, "четырех": 4,
    "пять": 5, "пяти": 5, "шесть": 6, "шести": 6,
    "семь": 7, "семи": 7, "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9, "десять": 10, "десяти": 10,
}


def _calendar_add(value: date, years: int = 0, months: int = 0) -> date:
    year = value.year + years
    month_index = value.month - 1 + months
    year += month_index // 12
    month = month_index % 12 + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _as_precision(value: date, precision: str) -> str:
    if precision == "year":
        return f"{value.year:04d}"
    if precision == "month":
        return f"{value.year:04d}-{value.month:02d}"
    return value.isoformat()


def _deadline_year(text: str) -> str | None:
    """Read a year only when the wording marks it as a target/deadline."""
    match = re.search(
        r"(?:\bby\b|\bno later than\b|\bnot later than\b|\bby the year\b|"
        r"\bк\b|\bдо\b|\bне позднее\b|\bне позже\b|\bк концу\b)\s*(?:the year\s*)?(?:of\s*)?(19\d{2}|20\d{2}|21\d{2})",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def normalize_deadline_date(
    statement_date: str | None,
    statement_precision: str | None,
    deadline_text: str | None,
    horizon_text: str | None = None,
) -> str | None:
    """Resolve an explicit or relative deadline without relying on an LLM date guess.

    Relative horizons are anchored only to a verified original statement date.
    Reduced statement dates produce reduced deadlines; unknown dates stay unknown.
    """
    expressions = [str(value).strip() for value in (deadline_text, horizon_text) if value and str(value).strip()]
    if not expressions:
        return None
    expression = " ".join(expressions)
    lowered = unicodedata.normalize("NFKC", expression).casefold()

    # Explicit ISO, numeric, or named month dates can be resolved without an anchor.
    for candidate in expressions:
        parsed, precision = parse_date(candidate)
        if parsed and precision in {"year", "month", "day"}:
            return parsed
        numeric = re.search(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](19\d{2}|20\d{2}|21\d{2})(?!\d)", candidate)
        if numeric:
            parsed, precision = parse_date(f"{int(numeric.group(3)):04d}-{int(numeric.group(2)):02d}-{int(numeric.group(1)):02d}")
            if parsed:
                return parsed
        month_match = re.search(
            r"(?<!\d\s)\b(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йя]\w*|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|january|february|march|april|may|june|july|august|september|october|november|december)\s+(19\d{2}|20\d{2}|21\d{2})\b",
            candidate,
            flags=re.IGNORECASE,
        )
        if month_match:
            month_name = month_match.group(1).casefold()
            month_prefixes = {
                "январ": 1, "january": 1, "феврал": 2, "february": 2,
                "март": 3, "march": 3, "апрел": 4, "april": 4,
                "май": 5, "мая": 5, "may": 5, "июн": 6, "june": 6,
                "июл": 7, "july": 7, "август": 8, "august": 8,
                "сентябр": 9, "september": 9, "октябр": 10, "october": 10,
                "ноябр": 11, "november": 11, "декабр": 12, "december": 12,
            }
            month_number = next((value for key, value in month_prefixes.items() if month_name.startswith(key)), None)
            if month_number:
                return f"{int(month_match.group(2)):04d}-{month_number:02d}"
        named_day = re.search(
            r"(?<!\d)(\d{1,2})\s+(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йя]\w*|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|january|february|march|april|may|june|july|august|september|october|november|december)\s+(19\d{2}|20\d{2}|21\d{2})(?!\d)",
            candidate,
            flags=re.IGNORECASE,
        )
        if named_day:
            month_name = named_day.group(2).casefold()
            month_prefixes = {
                "январ": 1, "january": 1, "феврал": 2, "february": 2,
                "март": 3, "march": 3, "апрел": 4, "april": 4,
                "май": 5, "мая": 5, "may": 5, "июн": 6, "june": 6,
                "июл": 7, "july": 7, "август": 8, "august": 8,
                "сентябр": 9, "september": 9, "октябр": 10, "october": 10,
                "ноябр": 11, "november": 11, "декабр": 12, "december": 12,
            }
            month_number = next((value for key, value in month_prefixes.items() if month_name.startswith(key)), None)
            if month_number:
                try:
                    return date(int(named_day.group(3)), month_number, int(named_day.group(1))).isoformat()
                except ValueError:
                    return None
        target_year = _deadline_year(candidate)
        if target_year:
            return target_year
        # A bare year is acceptable as an explicitly extracted deadline value.
        if re.fullmatch(r"\s*(19\d{2}|20\d{2}|21\d{2})\s*", candidate):
            return candidate.strip()

    # Natural-language calendar boundaries.
    if re.search(r"(?:до конца десятилет\w*|к концу десятилет\w*|by the end of (?:this )?decade|by decade.s end|end of the decade)", lowered):
        parsed_statement, precision = parse_date(statement_date)
        if parsed_statement and precision in {"year", "month", "day"}:
            decade_end_year = (int(parsed_statement[:4]) // 10) * 10 + 9
            return str(decade_end_year)

    if re.search(r"(?:следующ\w* весн\w*|к весн\w*|next spring|by spring)", lowered):
        parsed_statement, precision = parse_date(statement_date)
        if parsed_statement and precision in {"month", "day"}:
            year, month = map(int, parsed_statement[:7].split("-")) if precision == "month" else (int(parsed_statement[:4]), date.fromisoformat(parsed_statement).month)
            spring_year = year if month <= 2 else year + 1
            return f"{spring_year:04d}-05-31"
        return None

    if not statement_date or (statement_precision or "unknown") not in {"year", "month", "day"}:
        return None
    parsed_statement, parsed_precision = parse_date(statement_date)
    if not parsed_statement or parsed_precision != statement_precision:
        return None
    interval = date_interval(parsed_statement)
    if not interval:
        return None
    precision = parsed_precision
    # Use the end of the known interval as a conservative anchor for reduced dates.
    anchor = interval[1]

    duration = re.search(
        r"(?:через|в течение|в течениe|в ближайш\w*|в следующ\w*|в последующ\w*|"
        r"within(?: the)?|in(?: the)?|over the next|over next|for the next|during the next|next)\s+"
        r"(\d+|[а-яё]+|[a-z]+)(?:\s*(?:[-–—]|до)\s*(\d+|[а-яё]+|[a-z]+))?\s*"
        r"(лет|года?|годах|месяц\w*|месяцев|year|years|month|months)\b",
        lowered,
        flags=re.IGNORECASE,
    )
    if duration:
        def number(token: str) -> int | None:
            if token.isdigit():
                return int(token)
            return _NUMBER_WORDS.get(token.casefold())

        first = number(duration.group(1))
        last = number(duration.group(2)) if duration.group(2) else first
        if first is None or last is None or last < first or last > 100:
            return None
        amount = last
        unit = duration.group(3)
        is_month = unit.startswith("месяц") or unit.startswith("month")
        deadline = _calendar_add(anchor, months=amount) if is_month else _calendar_add(anchor, years=amount)
        return _as_precision(deadline, precision)
    return None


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
