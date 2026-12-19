"""Check or update the stored copies of official pages. Run by hand, never by the app.

    python -m src.refresh_sources            report which pages changed
    python -m src.refresh_sources --apply    also store changes that pass validation

Only exact addresses listed in data/sources.json on an allowed host are fetched,
one at a time, after the site's robots.txt is checked. A changed page is stored
only when the text it must contain is present and every structured fact that cites
it is still found in it. Otherwise the new text goes to data/refresh_review for a
person to read and the stored copy stays. COMSATS pages are marked "manual": its
robots.txt restricts automated AI clients, so they are saved from a browser.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from src.sources import (
    DOCUMENT_DIR,
    HEADER_END,
    ROOT,
    SOURCES_FILE,
    file_hash,
    load_manifest,
    snapshot_body,
)

ALLOWED_HOSTS = frozenset({
    "nust.edu.pk", "www.nu.edu.pk", "webdata.au.edu.pk", "khi.au.edu.pk", "www.au.edu.pk",
})
USER_AGENT = "Mozilla/5.0 (compatible; source-refresh/1.0)"
MAX_BYTES = 40 * 1024 * 1024
PAUSE_SECONDS = 2
REVIEW_DIR = ROOT / "data" / "refresh_review"

_BLOCK_TAGS = frozenset("p div li ul ol h1 h2 h3 h4 h5 h6 br section article table tr dl dt dd".split())
_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")


class _PageText(HTMLParser):
    """Visible text with one line per block and one line per table row."""

    def __init__(self, fill_merged: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self._fill = fill_merged
        self.parts: list[str] = []
        self._skip = 0
        self._cells = 0
        self._in_cell = False
        # Cells merged over several rows: column -> [rows still to fill, start, end in parts].
        self._merged: dict[int, list[int]] = {}

    def _fill_merged(self) -> None:
        """Repeat a merged cell in each row it covers, so no row loses its value."""
        while (cell := self._merged.get(self._cells)) and cell[0] > 0:
            cell[0] -= 1
            self.parts.append(" | " if self._cells else " ")
            self.parts.extend(self.parts[cell[1]:cell[2]])
            self._cells += 1

    def handle_starttag(self, tag, attrs):
        if tag in _SKIPPED_TAGS:
            self._skip += 1
        elif "fa-check" in (dict(attrs).get("class") or "").split():
            self.parts.append("Yes")  # a tick icon in an availability table
        elif tag == "tr":
            self.parts.append("\n")
            self._cells = 0
        elif tag == "table":
            self._merged = {}
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self._fill_merged()
            self.parts.append(" | " if self._cells else " ")
            span = dict(attrs).get("rowspan") or "1"
            rows = int(span) - 1 if self._fill and span.isdigit() else 0
            self._merged[self._cells] = [rows, len(self.parts), 0]
            self._cells += 1
            self._in_cell = True
        elif tag in _BLOCK_TAGS:
            self.parts.append(" " if self._in_cell else "\n")
        elif tag == "span":
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in _SKIPPED_TAGS and self._skip:
            self._skip -= 1
        elif tag in ("td", "th"):
            self._in_cell = False
            if self._cells - 1 in self._merged:
                self._merged[self._cells - 1][2] = len(self.parts)
        elif tag in ("tr", "table"):
            if tag == "tr":
                self._fill_merged()
            self._in_cell = False
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            # A line break in the HTML source is not a line break on the page.
            self.parts.append(re.sub(r"\s+", " ", data))


def page_text(html: str, fill_merged: bool = False) -> str:
    """Visible text of a page. Invisible characters, which can hide text, are removed.

    ``fill_merged`` repeats a cell merged over several rows in each of them. The NUST
    programme list needs it: one institution cell covers several programmes.
    """
    parser = _PageText(fill_merged)
    parser.feed(html)
    text = _INVISIBLE_RE.sub("", "".join(parser.parts)).replace("\u00a0", " ")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line.strip(" |"))


def main_content(text: str, start: str, end: str) -> str:
    """The lines from the last ``start`` heading up to the next ``end`` line.

    Menus and footers are left out. The FAST footer carries unrelated spam links, so
    a page whose content markers are missing is rejected instead of stored whole.
    """
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if re.search(start, line)]
    if not starts:
        raise ValueError(f"the start marker {start!r} is missing")
    for first in reversed(starts):
        last = next((i for i in range(first + 1, len(lines)) if re.search(end, lines[i])), None)
        if last is not None and last - first > 2:
            return "\n".join(lines[first:last])
    raise ValueError(f"the end marker {end!r} is missing")


def snapshot_file(record: dict, body: str, day: str) -> str:
    return (f"Official web page snapshot: {record['title']}\nURL: {record['url']}\n"
            f"Retrieved: {day}\n{HEADER_END}\n{body}\n")


def _robots_allow(url: str, cache: dict[str, RobotFileParser], session) -> bool:
    parts = urlsplit(url)
    if parts.netloc not in cache:
        parser = RobotFileParser()
        reply = session.get(f"{parts.scheme}://{parts.netloc}/robots.txt", timeout=30)
        parser.parse(reply.text.splitlines() if reply.status_code == 200 else [])
        cache[parts.netloc] = parser
    return cache[parts.netloc].can_fetch(USER_AGENT, url)


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.hostname in ALLOWED_HOSTS


def fetch(record: dict, session, robots: dict[str, RobotFileParser]) -> bytes:
    """The new content of one source: PDF bytes, or the main text of a page (UTF-8)."""
    url = record["url"]
    if not _allowed(url):
        raise ValueError("the address is not on an allowed official host")
    if not _robots_allow(url, robots, session):
        raise ValueError("robots.txt does not allow this address")
    reply = session.get(url, timeout=60)
    if not _allowed(reply.url):
        raise ValueError("the page redirected to another host")
    if reply.status_code != 200:
        raise ValueError(f"HTTP {reply.status_code}")
    if len(reply.content) > MAX_BYTES:
        raise ValueError("the file is larger than expected")
    if record["file"].lower().endswith(".pdf"):
        if not reply.content.startswith(b"%PDF"):
            raise ValueError("the reply is not a PDF")
        return reply.content
    reply.encoding = "utf-8"
    body = main_content(page_text(reply.text, record.get("fill_merged", False)), **record["extract"])
    missing = [phrase for phrase in record.get("must_contain", []) if phrase not in body]
    if missing:
        raise ValueError(f"expected text is missing: {missing}")
    return body.encode("utf-8")


def _broken_facts(file: str, path: Path) -> list[str]:
    """Ids of structured facts whose excerpt is not in the new copy of ``file``."""
    from src.facts import excerpts_missing_from

    return excerpts_missing_from(file, path)


def refresh(apply: bool = False, only: tuple[str, ...] = (), session=None) -> int:
    """Fetch, compare and optionally store. Returns the number of problems."""
    if session is None:
        import requests

        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
    records = load_manifest()
    robots: dict[str, RobotFileParser] = {}
    today = date.today().isoformat()
    problems = stored = 0
    for record in records:
        file = record["file"]
        if only and file not in only:
            continue
        if record.get("refresh") != "auto":
            print(f"manual     {file}: save it from a browser ({record['url'] or 'no address'})")
            continue
        try:
            content = fetch(record, session, robots)
        except Exception as error:  # noqa: BLE001 - one bad page must not stop the others
            problems += 1
            print(f"FAILED     {file}: {error}. The stored copy is kept.")
            continue
        finally:
            time.sleep(PAUSE_SECONDS)
        path = DOCUMENT_DIR / file
        is_text = file.lower().endswith(".txt")
        old = b""
        if path.is_file():
            old = (snapshot_body(path.read_text(encoding="utf-8")).encode("utf-8")
                   if is_text else path.read_bytes())
        if old == content:
            print(f"unchanged  {file}")
            continue
        data = (snapshot_file(record, content.decode("utf-8"), today).encode("utf-8")
                if is_text else content)
        REVIEW_DIR.mkdir(parents=True, exist_ok=True)
        review = REVIEW_DIR / file
        review.write_bytes(data)
        broken = _broken_facts(file, review)
        if broken:
            problems += 1
            print(f"REVIEW     {file}: changed, and these facts no longer match: "
                  f"{', '.join(broken)}. New copy: {review}")
            continue
        if not apply:
            print(f"changed    {file}: all facts still match. Run with --apply to store it.")
            continue
        path.write_bytes(data)
        review.unlink()
        record["sha256"], record["retrieved_on"] = file_hash(path), today
        stored += 1
        print(f"stored     {file}")
    if stored:
        SOURCES_FILE.write_text(
            json.dumps({"sources": records}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"{stored} file(s) stored. Rebuild the index: python -m src.ingest")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--apply", action="store_true", help="store changes that pass validation")
    parser.add_argument("files", nargs="*", help="only these files (default: all)")
    args = parser.parse_args()
    return 1 if refresh(args.apply, tuple(args.files)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
