"""Fill missing homepage and internal-page text in the existing Part B corpus.

Uses only the shared domain inventory and site_text.sqlite3. No Part A database read.
Runs one resumable completion pass; existing page text is never replaced.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
import os
import re
import sqlite3
import time
import unicodedata
import zlib

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import trafilatura

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_DB = ROOT / "output/partb/domains.sqlite3"
TEXT_DB = ROOT / "output/partb/site_text.sqlite3"

USER_AGENT = os.environ.get("HELLAS_USER_AGENT", "")
WORKERS = 12
SHUFFLE_SEED = 3352606  # Random order across the full inventory if interrupted
PAGES_PER_SITE = 4  # Homepage plus up to three internal pages
MAX_INTERNAL_ATTEMPTS = 10
SITE_DELAY_SECONDS = 1.0
TIMEOUT = (5, 12)  # Connect and read timeouts in seconds
MAX_HTML_BYTES = 2_000_000
MAX_TEXT_CHARS = 140_000
MIN_WORDS = 10
MIN_FREE_GB = 8
PROGRESS_EVERY = 100

WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
BAD_EXT = re.compile(r"\.(?:pdf|zip|gz|jpg|jpeg|png|gif|webp|svg|mp3|mp4|avi|css|js|xml|json|exe|docx?|xlsx?|pptx?)(?:$|[?#])", re.I)
GOOD_PATH = re.compile(
    r"about|services?|products?|projects?|company|profile|who-we-are|"
    r"σχετικ|υπηρεσ|προϊον|εταιρ|ποιοι|δραστηρι|παρουσιασ|"
    r"education|health|tourism|news|article|blog|category|"
    r"εκπαιδ|υγει|τουρισ|ειδησ|αρθρ|νεα|οργανισμ",
    re.I,
)
BAD_PATH = re.compile(r"login|register|signup|cart|checkout|privacy|cookies|terms|gdpr|wp-admin|wp-json|search|tag/", re.I)


def connect(path=TEXT_DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA wal_autocheckpoint=500")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sites (
            host TEXT PRIMARY KEY,
            suffix TEXT NOT NULL,
            status TEXT NOT NULL,
            pages_saved INTEGER NOT NULL,
            last_error TEXT,
            attempted_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS sites_status ON sites(status);
        CREATE TABLE IF NOT EXISTS pages (
            host TEXT NOT NULL,
            url TEXT NOT NULL,
            is_home INTEGER NOT NULL,
            words INTEGER NOT NULL,
            greek_share REAL NOT NULL,
            text_hash TEXT NOT NULL,
            title TEXT,
            fetched_at TEXT NOT NULL,
            payload BLOB NOT NULL,
            source TEXT NOT NULL DEFAULT 'live',
            PRIMARY KEY (host, url)
        );
        CREATE INDEX IF NOT EXISTS pages_host ON pages(host, is_home);
        CREATE INDEX IF NOT EXISTS pages_hash ON pages(text_hash);
        CREATE TABLE IF NOT EXISTS page_completion_pass (
            host TEXT PRIMARY KEY,
            pages_before INTEGER NOT NULL,
            pages_after INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            attempted_at TEXT NOT NULL
        );
    """)
    return db


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def host_of(url):
    try:
        part = urlsplit(url)
        if part.scheme not in ("http", "https") or part.username or part.password:
            return ""
        name = (part.hostname or "").lower().rstrip(".").encode("idna").decode("ascii")
        return name.removeprefix("www.")
    except (ValueError, UnicodeError):
        return ""


def clean_url(url):
    part = urlsplit(urldefrag(url)[0])
    if part.scheme not in ("http", "https"):
        return ""
    # Ignore query parameters (tracking, sorting, pagination) for this small site sample.
    return urlunsplit((part.scheme.lower(), part.netloc.lower(), part.path or "/", "", ""))


def is_same_site(url, host):
    return host_of(url) == host


def robot_policy(session, url, cache):
    origin = urlsplit(url)
    root = f"{origin.scheme}://{origin.netloc}"
    if root not in cache:
        policy = RobotFileParser()
        policy.set_url(root + "/robots.txt")
        policy.parse([])  # A missing robots.txt is not an implicit disallow.
        deny = False
        crawl_delay = SITE_DELAY_SECONDS
        try:
            with session.get(policy.url, timeout=TIMEOUT, allow_redirects=False, stream=True) as response:
                if response.status_code in (401, 403):
                    deny = True
                elif response.status_code == 200:
                    chunks = bytearray()
                    for block in response.iter_content(chunk_size=16_384):
                        chunks.extend(block)
                        if len(chunks) > 500_000:
                            break
                    if len(chunks) <= 500_000:
                        policy.parse(chunks.decode("utf-8", "replace").splitlines())
                        d = policy.crawl_delay(USER_AGENT.split("/", 1)[0])
                        if isinstance(d, (int, float)) and d >= 0:
                            if d > 60:
                                deny = True  # Skip sites requiring longer intervals.
                            else:
                                crawl_delay = max(crawl_delay, float(d))
        except requests.RequestException:
            pass  # Unknown robots policy, not an explicit disallow.
        cache[root] = (policy, deny, crawl_delay)
    policy, deny, delay = cache[root]
    return (not deny and policy.can_fetch(USER_AGENT, url)), delay


def download_html(session, url, host, robot_cache, delay_state):
    """Follow only same-site redirects; enforce robots and bounded response size."""
    url = clean_url(url)
    for _ in range(5):
        if not url or not is_same_site(url, host):
            return None, url, "external_redirect"
        allowed, delay = robot_policy(session, url, robot_cache)
        if not allowed:
            return None, url, "robots_disallow"
        pause = delay_state[0] + delay - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        delay_state[0] = time.monotonic()
        try:
            with session.get(url, timeout=TIMEOUT, allow_redirects=False, stream=True) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        return None, url, "empty_redirect"
                    url = clean_url(urljoin(url, location))
                    continue
                if response.status_code != 200:
                    return None, url, f"http_{response.status_code}"
                if "html" not in response.headers.get("Content-Type", "").lower():
                    return None, url, "not_html"
                content = bytearray()
                start = time.monotonic()
                for block in response.iter_content(chunk_size=32_768):
                    content.extend(block)
                    if len(content) > MAX_HTML_BYTES:
                        return None, url, "too_large"
                    if time.monotonic() - start > 35:
                        return None, url, "download_timeout"
                return bytes(content), url, "ok"
        except requests.RequestException as exc:
            return None, url, type(exc).__name__
    return None, url, "too_many_redirects"


def extract_page(html, url):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True)[:300] if soup.title else ""
    candidates = []
    seen = set()
    host = host_of(url)
    for a in soup.select("a[href]"):
        href = a.get("href")
        if not href:
            continue
        try:
            candidate = clean_url(urljoin(url, href))
        except ValueError:
            continue
        if not candidate or not is_same_site(candidate, host) or candidate in seen:
            continue
        path = unquote(urlsplit(candidate).path)
        if path in ("", "/") or BAD_EXT.search(path) or BAD_PATH.search(path):
            continue
        seen.add(candidate)
        score = 2 if GOOD_PATH.search(path) else 0
        score += 1 if path.count("/") <= 3 else 0
        candidates.append((-score, len(path), candidate))
    candidates.sort()

    content = trafilatura.extract(
        html, url=url, output_format="txt", include_comments=False,
        include_tables=True, favor_precision=True,
    )
    if not content:
        # Short service pages are sometimes missed by precision-oriented extraction.
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
            tag.decompose()
        container = soup.find("main") or soup.find("article") or soup.body or soup
        content = container.get_text(" ", strip=True)
    text = unicodedata.normalize("NFC", content or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()[:MAX_TEXT_CHARS]
    tokens = WORDS.findall(text)
    if len(tokens) < MIN_WORDS:
        return None, [c[-1] for c in candidates[:30]]
    greek_share = sum(bool(GREEK.search(t)) for t in tokens) / len(tokens)
    content_hash = sha256(re.sub(r"\s+", " ", text).casefold().encode("utf-8")).hexdigest()
    return (len(tokens), greek_share, content_hash, title, zlib.compress(text.encode("utf-8"), 3)), [c[-1] for c in candidates[:30]]



def fetch_site(host, suffix, existing_pages):
    """Fetch only the missing pages; homepage HTML may be read to find links."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})
    session.mount("http://", HTTPAdapter(max_retries=Retry(total=0)))
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=0)))
    robots = {}
    delay_state = [0.0]
    saved_urls = {clean_url(url) for url, _ in existing_pages}
    saved_count = len(existing_pages)
    have_home = any(is_home for _, is_home in existing_pages)
    new_pages = []
    last_error = "unavailable"
    try:
        home_url, homepage_links = "", []
        for first in (f"https://{host}/", f"https://www.{host}/", f"http://{host}/"):
            html, url, reason = download_html(session, first, host, robots, delay_state)
            if html is None:
                last_error = reason
                if reason == "robots_disallow":
                    return host, suffix, "blocked", last_error, new_pages, saved_count
                continue
            home_url = url
            result, homepage_links = extract_page(html, url)
            if result and not have_home and url not in saved_urls and saved_count < PAGES_PER_SITE:
                new_pages.append((host, url, 1, *result))
                saved_urls.add(url)
            elif not result:
                last_error = "short_or_empty_homepage"
            break
        if not home_url:
            return host, suffix, "failed", last_error, new_pages, saved_count

        attempts = 0
        for candidate in homepage_links:
            if saved_count + len(new_pages) >= PAGES_PER_SITE or attempts >= MAX_INTERNAL_ATTEMPTS:
                break
            if candidate == home_url or candidate in saved_urls:
                continue
            attempts += 1
            html, url, reason = download_html(session, candidate, host, robots, delay_state)
            if html is None or url in saved_urls:
                continue
            result, _ = extract_page(html, url)
            if result:
                new_pages.append((host, url, 0, *result))
                saved_urls.add(url)

        return host, suffix, "ok" if (saved_count + len(new_pages)) else "no_text", None, new_pages, saved_count
    except Exception as exc:
        return host, suffix, "failed", type(exc).__name__, new_pages, saved_count
    finally:
        session.close()


def free_gb():
    usage = os.statvfs(TEXT_DB.parent)
    return usage.f_bavail * usage.f_frsize / 1024**3


def run():
    if not INVENTORY_DB.is_file():
        raise SystemExit(f"Inventory database not found: {INVENTORY_DB}")
    if "@" not in USER_AGENT:
        raise SystemExit("Set HELLAS_USER_AGENT to a bot name with a real contact email.")

    with sqlite3.connect(INVENTORY_DB.as_uri() + "?mode=ro", uri=True) as inventory, connect() as db:
        if free_gb() < MIN_FREE_GB:
            raise SystemExit(f"Less than {MIN_FREE_GB} GiB free; not starting.")
        total = inventory.execute("SELECT COUNT(*) FROM domains").fetchone()[0]
        text_before = db.execute("SELECT COUNT(DISTINCT host) FROM pages").fetchone()[0]
        previous = db.execute("SELECT COUNT(*) FROM page_completion_pass").fetchone()[0]
        print(f"Inventory: {total:,} | domains with saved text: {text_before:,} | "
              f"already completed in this pass: {previous:,}", flush=True)
        print("Part A database: NOT USED. All existing pages remain untouched.", flush=True)

        inventory.execute("PRAGMA temp_store=FILE")
        inventory.create_function("sample_rank", 1, lambda host:
            sha256((str(SHUFFLE_SEED) + host).encode("utf-8")).hexdigest()[:16],
            deterministic=True)
        rows = inventory.execute("SELECT host, suffix FROM domains ORDER BY sample_rank(host)")

        def remaining():
            for host, suffix in rows:
                if db.execute("SELECT 1 FROM page_completion_pass WHERE host=?", (host,)).fetchone():
                    continue
                existing = db.execute(
                    "SELECT url, is_home FROM pages WHERE host=? ORDER BY is_home DESC, url", (host,)
                ).fetchall()
                if len(existing) >= PAGES_PER_SITE:
                    continue
                yield host, suffix, existing

        items = iter(remaining())
        processed_now = 0
        pages_now = 0
        newly_covered = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            pending = {}

            def submit_one():
                try:
                    host, suffix, existing = next(items)
                except StopIteration:
                    return False
                future = pool.submit(fetch_site, host, suffix, existing)
                pending[future] = host
                return True

            for _ in range(WORKERS * 2):
                if not submit_one():
                    break
            try:
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        pending.pop(future)
                        host, suffix, outcome, reason, pages, count_before = future.result()
                        with db:
                            inserted = 0
                            for phost, url, is_home, words, share, digest, title, payload in pages:
                                inserted += db.execute("""
                                    INSERT OR IGNORE INTO pages
                                    (host, url, is_home, words, greek_share, text_hash,
                                     title, fetched_at, payload, source)
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'live')
                                """, (phost, url, is_home, words, share, digest, title,
                                      now(), sqlite3.Binary(payload))).rowcount
                            final_count = db.execute(
                                "SELECT COUNT(*) FROM pages WHERE host=?", (host,)
                            ).fetchone()[0]
                            previous_status = db.execute(
                                "SELECT status FROM sites WHERE host=?", (host,)
                            ).fetchone()
                            status = ("ok" if inserted or (final_count and outcome == "ok") else
                                      previous_status[0] if final_count and previous_status else outcome)
                            db.execute("""
                                INSERT INTO sites(host,suffix,status,pages_saved,last_error,attempted_at)
                                VALUES(?,?,?,?,?,?)
                                ON CONFLICT(host) DO UPDATE SET
                                    status=excluded.status,
                                    pages_saved=excluded.pages_saved,
                                    last_error=excluded.last_error,
                                    attempted_at=excluded.attempted_at
                            """, (host, suffix, status, final_count, reason, now()))
                            db.execute("""
                                INSERT INTO page_completion_pass
                                (host,pages_before,pages_after,outcome,attempted_at)
                                VALUES(?,?,?,?,?)
                            """, (host, count_before, final_count, outcome, now()))
                        processed_now += 1
                        pages_now += inserted
                        if count_before == 0 and final_count > 0:
                            newly_covered += 1
                        if processed_now % PROGRESS_EVERY == 0:
                            print(f"This pass: {processed_now:,} sites | +{pages_now:,} pages | "
                                  f"+{newly_covered:,} newly covered domains | "
                                  f"free: {free_gb():.1f} GiB", flush=True)
                        if free_gb() < MIN_FREE_GB:
                            print("Stopping: disk reserve reached.", flush=True)
                            for f in pending:
                                f.cancel()
                            return
                        submit_one()
            except KeyboardInterrupt:
                print("Stopping after in-flight requests; committed pages are safe.", flush=True)
                for f in pending:
                    f.cancel()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        text_after = db.execute("SELECT COUNT(DISTINCT host) FROM pages").fetchone()[0]
        done = db.execute("SELECT COUNT(*) FROM page_completion_pass").fetchone()[0]
        print(f"Completion pass finished: {done:,} sites checked (<{PAGES_PER_SITE} saved pages); "
              f"+{pages_now:,} pages in this run; text coverage {text_before:,} -> {text_after:,} "
              f"of {total:,} domains.", flush=True)


if __name__ == "__main__":
    run()
