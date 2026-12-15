"""Unified web and news search for agents.

One search tool (``web.search``) sits in front of a small provider registry.
Web providers return general search results; news providers read public
RSS/Atom feeds.  Each result is normalised to the same title/url/snippet/source
shape, merged and deduplicated, and every provider attempt is bounded so a
blocked or empty source falls through to the next one instead of failing the
whole call.

Providers only build URLs and parse responses.  The caller supplies the HTTP
fetcher, so this module shares the ability runner's public-address checks,
redirect guard, timeout and cancellation instead of opening its own sockets.
``news.headlines`` remains as a compatibility entry point over the same news
providers.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Callable

DEFAULT_TEXT_CHARS = 20_000
DEFAULT_LIMIT = 10
MAX_LIMIT = 50
MAX_QUERY_CHARS = 500
MAX_TITLE_CHARS = 300
MAX_SNIPPET_CHARS = 400
DEFAULT_TIMEOUT = 15.0
MAX_TIMEOUT = 30.0

_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "svg", "head", "template", "iframe"})
_BLOCK_TAGS = frozenset({
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "nav", "main", "aside",
})


class WebSearchError(ValueError):
    """A search failure that names the provider and the next action."""


class _ReadableText(HTMLParser):
    """Collect the visible text of an HTML document, one block per line."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIPPED_TAGS:
            self.skipping += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIPPED_TAGS:
            self.skipping = max(0, self.skipping - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def html_to_text(document: str, max_chars: int = DEFAULT_TEXT_CHARS) -> str:
    """Readable text of an HTML page: no scripts or styles, whitespace collapsed."""
    parser = _ReadableText()
    try:
        parser.feed(document)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed markup still yields the text seen so far
        pass
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"


def _feed_local_name(tag) -> str:
    """An XML tag without its namespace, lowercased."""
    return str(tag or "").rsplit("}", 1)[-1].lower()


def _feed_text(value, limit: int = 600) -> str:
    """Readable, whitespace-collapsed feed text (descriptions often contain HTML)."""
    text = html_to_text(str(value or ""), limit)
    return " ".join(text.split())[:limit]


def _feed_date(value) -> str:
    """A feed timestamp as ``YYYY-MM-DD``, for filtering and grouping."""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = parsedate_to_datetime(text)
        if parsed is not None:
            return parsed.date().isoformat()
    except (TypeError, ValueError, OverflowError):
        pass
    match = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return match.group(0) if match else ""


def _feed_child(node, names: tuple[str, ...], limit: int = 600) -> str:
    """The first non-empty child whose local name is in ``names``."""
    for child in list(node):
        if _feed_local_name(child.tag) not in names:
            continue
        # Descriptions often contain inline HTML parsed as child elements; join
        # all text segments so a title/summary is not cut at the first tag.
        value = "".join(child.itertext()) or child.get("href") or ""
        if str(value).strip():
            return _feed_text(value, limit)
    return ""


def _feed_link(node) -> str:
    """The item's preferred link: an alternate link, then ``id`` (Atom)."""
    fallback = ""
    for child in list(node):
        if _feed_local_name(child.tag) != "link":
            continue
        value = "".join(child.itertext()).strip() or str(child.get("href") or "").strip()
        if not value:
            continue
        rel = str(child.get("rel") or "").strip().lower()
        if rel in ("", "alternate"):
            return _feed_text(value, 1_000)
        if not fallback and rel != "enclosure":
            fallback = _feed_text(value, 1_000)
    if fallback:
        return fallback
    return _feed_child(node, ("id",), 1_000)


def _feed_items(root, include_summary: bool = False) -> list[dict]:
    """RSS ``item`` and Atom ``entry`` elements as compact headline records."""
    items = []
    for node in root.iter():
        if _feed_local_name(node.tag) not in {"item", "entry"}:
            continue
        title = _feed_child(node, ("title",), 300)
        link = _feed_link(node)
        source = _feed_child(node, ("source",), 120)
        published = _feed_child(node, ("pubdate", "published", "updated", "date"), 120)
        if not title and not link:
            continue
        item = {"title": title, "link": link, "source": source,
                "published": published, "date": _feed_date(published)}
        if include_summary:
            item["summary"] = _feed_child(node, ("description", "summary", "content"), 400)
        items.append(item)
    return items


def _feed_title(root) -> str:
    """The channel or feed title, if the document names one."""
    for node in root.iter():
        if _feed_local_name(node.tag) not in {"channel", "feed"}:
            continue
        title = _feed_child(node, ("title",), 200)
        if title:
            return title
    return ""


def parse_feed(body: str, include_summary: bool = False) -> tuple[list[dict], str]:
    """Parse RSS/Atom XML into compact items and the feed title."""
    raw = str(body or "")
    if not raw.strip():
        raise WebSearchError("empty body")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as error:
        raise WebSearchError("not valid RSS or Atom XML") from error
    if not any(_feed_local_name(node.tag) in {"rss", "feed", "channel", "rdf"}
               for node in root.iter()):
        raise WebSearchError("XML is not an RSS or Atom feed")
    return _feed_items(root, include_summary=include_summary), _feed_title(root)


def _clean(value, limit: int) -> str:
    text = " ".join(html_to_text(str(value or ""), max(limit * 2, 600)).split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _host(url: str) -> str:
    try:
        host = urllib.parse.urlsplit(url).netloc.lower()
    except ValueError:
        return ""
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    if host.startswith("www."):
        host = host[4:]
    return host


def _valid_url(url: str) -> bool:
    return str(url or "").strip().startswith(("http://", "https://"))


def _query_words(query: str) -> list[str]:
    return [word for word in re.split(r"\W+", str(query or "").lower()) if len(word) >= 2]


def _matches_query(item: dict, query: str) -> bool:
    words = _query_words(query)
    if not words:
        return True
    haystack = f"{item.get('title') or ''} {item.get('summary') or item.get('snippet') or ''}".lower()
    return all(word in haystack for word in words)


def _number(value, default: float, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return default
    return max(low, min(high, parsed))


def _flag(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _limit(options: dict, default: int = DEFAULT_LIMIT) -> int:
    try:
        return max(1, min(MAX_LIMIT, int(options.get("limit") or default)))
    except (TypeError, ValueError, OverflowError):
        return default


def _json_body(body: str, name: str) -> dict:
    """Parse a JSON object response or raise an actionable provider error."""
    try:
        data = json.loads(str(body or ""))
    except (TypeError, ValueError) as error:
        raise WebSearchError(f"not valid {name} JSON") from error
    if not isinstance(data, dict):
        raise WebSearchError(f"not valid {name} JSON")
    return data


def _epoch_date(value) -> str:
    """An epoch timestamp (seconds) as ``YYYY-MM-DD``, or an ISO date string."""
    try:
        stamp = float(value)
    except (TypeError, ValueError, OverflowError):
        return _feed_date(value)
    if stamp != stamp or stamp <= 0 or stamp > 4_102_444_800:
        return ""
    try:
        return datetime.fromtimestamp(stamp, timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return ""


def _static_url(url: str) -> Callable[[str, dict], str]:
    def build(_query: str, _options: dict) -> str:
        return url
    return build


def _google_news_url(query: str, options: dict) -> str:
    base = "https://news.google.com/rss"
    separator = "?"
    if query:
        base = ("https://news.google.com/rss/search?q="
                + urllib.parse.quote_plus(query))
        separator = "&"
    region = str(options.get("region") or "").strip().upper()
    language = str(options.get("language") or "en").strip().lower() or "en"
    if region:
        code = language.split("-")[0]
        hl = language if "-" in language else f"{code}-{region}"
        return (f"{base}{separator}hl={urllib.parse.quote_plus(hl)}"
                f"&gl={urllib.parse.quote_plus(region)}"
                f"&ceid={urllib.parse.quote_plus(region)}"
                f":{urllib.parse.quote_plus(code)}")
    return base


def _bing_news_url(query: str, options: dict) -> str:
    search = urllib.parse.quote_plus(query or "world news")
    region = str(options.get("region") or "").strip().upper()
    market = f"&setmkt=en-{region}" if region else ""
    return f"https://www.bing.com/news/search?q={search}&format=RSS{market}"


def _bing_web_url(query: str, options: dict) -> str:
    params = {"q": query, "format": "RSS"}
    region = str(options.get("region") or "").strip().upper()
    language = str(options.get("language") or "en").strip().lower() or "en"
    if region:
        params["setmkt"] = f"{language}-{region}"
    params["setlang"] = language
    return "https://www.bing.com/search?" + urllib.parse.urlencode(params)


def _duckduckgo_url(query: str, options: dict) -> str:
    params = {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
    region = str(options.get("region") or "").strip().lower()
    language = str(options.get("language") or "en").strip().lower().split("-")[0] or "en"
    if region:
        params["kl"] = f"{region}-{language}"
    return "https://api.duckduckgo.com/?" + urllib.parse.urlencode(params)


def _normalise_item(item: dict, provider: str, kind: str,
                    include_summary: bool) -> dict | None:
    url = str(item.get("url") or item.get("link") or "").strip()
    if url.startswith("//"):
        url = "https:" + url
    if not _valid_url(url):
        return None
    title = _clean(item.get("title") or _host(url), MAX_TITLE_CHARS)
    result = {
        "title": title,
        "url": url,
        "source": _clean(item.get("source"), 120) or _host(url),
        "kind": kind,
        "provider": provider,
    }
    if item.get("published"):
        result["published"] = str(item["published"])[:120]
    if item.get("date"):
        result["date"] = str(item["date"])[:10]
    if include_summary:
        snippet = _clean(item.get("summary") or item.get("description")
                         or item.get("snippet") or "", MAX_SNIPPET_CHARS)
        if snippet:
            result["snippet"] = snippet
    return result


def _normalise_news_item(item: dict, provider: str, include_summary: bool) -> dict | None:
    return _normalise_item(item, provider, "news", include_summary)


def _normalise_web_item(item: dict, provider: str, include_summary: bool) -> dict | None:
    return _normalise_item(item, provider, "web", include_summary)


def _normalise_list(items: list[dict], provider: str, kind: str,
                    options: dict) -> list[dict]:
    include_summary = bool(options.get("include_summary"))
    return [result for result in (
        _normalise_item(item, provider, kind, include_summary) for item in items) if result]


def _mojeek_url(query: str, options: dict) -> str:
    return "https://www.mojeek.com/search?" + urllib.parse.urlencode({"q": query, "fmt": "rss"})


def _wikipedia_url(query: str, options: dict) -> str:
    language = str(options.get("language") or "en").strip().lower().split("-")[0] or "en"
    params = {"action": "query", "list": "search", "srsearch": query,
              "format": "json", "srlimit": _limit(options), "utf8": "1"}
    return f"https://{language}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)


def _hackernews_url(query: str, options: dict) -> str:
    return "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode({
        "query": query, "tags": "story", "hitsPerPage": _limit(options)})


def _reddit_url(query: str, options: dict) -> str:
    return "https://www.reddit.com/search.json?" + urllib.parse.urlencode({
        "q": query, "limit": _limit(options), "sort": "relevance", "raw_json": "1"})


def _stackexchange_url(query: str, options: dict) -> str:
    return "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode({
        "order": "desc", "sort": "relevance", "q": query, "site": "stackoverflow",
        "pagesize": _limit(options), "filter": "default"})


def _github_url(query: str, options: dict) -> str:
    return "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
        "q": query, "per_page": _limit(options), "sort": "stars", "order": "desc"})


def _github_issues_url(query: str, options: dict) -> str:
    return "https://api.github.com/search/issues?" + urllib.parse.urlencode({
        "q": query, "per_page": _limit(options), "sort": "updated", "order": "desc"})


def _arxiv_url(query: str, options: dict) -> str:
    params = {"search_query": f"all:{query}", "start": 0,
              "max_results": _limit(options), "sortBy": "relevance",
              "sortOrder": "descending"}
    return "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)


def _crossref_url(query: str, options: dict) -> str:
    return "https://api.crossref.org/works?" + urllib.parse.urlencode({
        "query": query, "rows": _limit(options)})


def _openalex_url(query: str, options: dict) -> str:
    return "https://api.openalex.org/works?" + urllib.parse.urlencode({
        "search": query, "per-page": _limit(options)})


def _pubmed_url(query: str, options: dict) -> str:
    return "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode({
        "db": "pubmed", "term": query, "retmode": "json",
        "retmax": _limit(options), "sort": "relevance"})


def _semanticscholar_url(query: str, options: dict) -> str:
    return "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode({
        "query": query, "limit": _limit(options),
        "fields": "title,url,abstract,year,venue,authors"})


def _yahoo_news_url(query: str, options: dict) -> str:
    if query:
        return "https://news.search.yahoo.com/rss?" + urllib.parse.urlencode({"p": query})
    return "https://news.yahoo.com/rss/"


def _hnrss_url(query: str, options: dict) -> str:
    if query:
        return "https://hnrss.org/newest?" + urllib.parse.urlencode({"q": query})
    return "https://hnrss.org/frontpage"


class WebSearchProvider:
    """One search source: URL construction, parsing and catalog metadata."""

    id = ""
    kind = "web"
    label = ""
    description = ""
    groups: tuple[str, ...] = ()

    def build_url(self, query: str, options: dict) -> str:
        raise NotImplementedError

    def fetch_feed(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        """RSS/Atom providers return compact feed items and a feed title."""
        raise WebSearchError("this provider does not return a feed")

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        """Return normalised results and an optional feed/title label."""
        raise NotImplementedError


class BingWebProvider(WebSearchProvider):
    id = "bing"
    kind = "web"
    label = "Bing web"
    description = "Bing web search RSS feed."
    groups = ("core",)

    def build_url(self, query: str, options: dict) -> str:
        return _bing_web_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = parse_feed(body, include_summary=True)
        results = [item for item in (
            _normalise_web_item(entry, self.id, bool(options.get("include_summary")))
            for entry in items) if item]
        return results, title


class DuckDuckGoProvider(WebSearchProvider):
    id = "duckduckgo"
    kind = "web"
    label = "DuckDuckGo"
    description = "DuckDuckGo Instant Answer JSON results."
    groups = ("core",)

    def build_url(self, query: str, options: dict) -> str:
        return _duckduckgo_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "DuckDuckGo")
        include_summary = bool(options.get("include_summary"))
        raw: list[dict] = []

        def add(title, url, snippet=""):
            url = str(url or "").strip()
            if url.startswith("//"):
                url = "https:" + url
            if not url:
                return
            raw.append({"title": title or url, "url": url,
                        "snippet": snippet or "", "source": _host(url)})

        abstract = str(data.get("AbstractText") or "").strip()
        if abstract and data.get("AbstractURL"):
            add(data.get("Heading") or abstract, data.get("AbstractURL"), abstract)
        results = data.get("Results")
        if isinstance(results, list):
            for item in results:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("Text") or "").strip()
                title, snippet = text, ""
                if " - " in text:
                    title, snippet = text.split(" - ", 1)
                add(title, item.get("FirstURL"), snippet or text)
        topics = data.get("RelatedTopics")
        stack = list(topics) if isinstance(topics, list) else []
        while stack and len(raw) < 20:
            item = stack.pop(0)
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("Topics"), list):
                stack.extend(item["Topics"])
                continue
            text = str(item.get("Text") or "").strip()
            title, snippet = text, ""
            if " - " in text:
                title, snippet = text.split(" - ", 1)
            add(title, item.get("FirstURL"), snippet or text)
        cleaned = [result for result in (
            _normalise_web_item(entry, self.id, include_summary) for entry in raw) if result]
        return cleaned, ""


class WikipediaProvider(WebSearchProvider):
    id = "wikipedia"
    kind = "web"
    label = "Wikipedia"
    description = "Encyclopedia article search in the requested language."
    groups = ("core", "reference", "encyclopedia")

    def build_url(self, query: str, options: dict) -> str:
        return _wikipedia_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Wikipedia")
        query_block = data.get("query")
        search = query_block.get("search") if isinstance(query_block, dict) else None
        language = str(options.get("language") or "en").strip().lower().split("-")[0] or "en"
        raw: list[dict] = []
        for entry in search if isinstance(search, list) else []:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            page_id = entry.get("pageid")
            if page_id:
                url = f"https://{language}.wikipedia.org/?curid={urllib.parse.quote(str(page_id))}"
            else:
                url = (f"https://{language}.wikipedia.org/wiki/"
                       + urllib.parse.quote(title.replace(" ", "_")))
            raw.append({"title": title, "url": url,
                        "snippet": entry.get("snippet") or "",
                        "source": "Wikipedia",
                        "date": _feed_date(entry.get("timestamp"))})
        return _normalise_list(raw, self.id, "web", options), ""


class HackerNewsProvider(WebSearchProvider):
    id = "hackernews"
    kind = "web"
    label = "Hacker News"
    description = "Hacker News stories via the Algolia search API."
    groups = ("core", "developer", "social", "tech")

    def build_url(self, query: str, options: dict) -> str:
        return _hackernews_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Hacker News")
        hits = data.get("hits")
        raw: list[dict] = []
        for hit in hits if isinstance(hits, list) else []:
            if not isinstance(hit, dict):
                continue
            object_id = hit.get("objectID")
            url = str(hit.get("url") or "").strip()
            if not url and object_id:
                url = f"https://news.ycombinator.com/item?id={object_id}"
            created = str(hit.get("created_at") or "").strip()
            raw.append({"title": hit.get("title") or hit.get("story_title") or "",
                        "url": url,
                        "snippet": hit.get("story_text") or hit.get("comment_text") or "",
                        "source": "Hacker News", "published": created,
                        "date": _feed_date(created)})
        return _normalise_list(raw, self.id, "web", options), ""


class RedditProvider(WebSearchProvider):
    id = "reddit"
    kind = "web"
    label = "Reddit"
    description = "Reddit post search JSON results."
    groups = ("social", "community")

    def build_url(self, query: str, options: dict) -> str:
        return _reddit_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Reddit")
        listing = data.get("data") if isinstance(data.get("data"), dict) else {}
        children = listing.get("children")
        raw: list[dict] = []
        for child in children if isinstance(children, list) else []:
            if not isinstance(child, dict):
                continue
            post = child.get("data") if isinstance(child.get("data"), dict) else {}
            permalink = str(post.get("permalink") or "").strip()
            url = post.get("url_overridden_by_dest") or post.get("url") or ""
            if not _valid_url(str(url)) and permalink:
                url = "https://www.reddit.com" + permalink
            subreddit = str(post.get("subreddit") or "").strip()
            raw.append({"title": post.get("title") or "", "url": url,
                        "snippet": post.get("selftext") or "",
                        "source": f"r/{subreddit}" if subreddit else "Reddit",
                        "date": _epoch_date(post.get("created_utc"))})
        return _normalise_list(raw, self.id, "web", options), ""


class StackExchangeProvider(WebSearchProvider):
    id = "stackexchange"
    kind = "web"
    label = "Stack Overflow"
    description = "Stack Overflow and Stack Exchange question search."
    groups = ("developer", "reference")

    def build_url(self, query: str, options: dict) -> str:
        return _stackexchange_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Stack Exchange")
        entries = data.get("items")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            raw.append({"title": entry.get("title") or "",
                        "url": entry.get("link") or "",
                        "snippet": entry.get("body") or entry.get("excerpt") or "",
                        "source": "Stack Overflow",
                        "date": _epoch_date(entry.get("creation_date"))})
        return _normalise_list(raw, self.id, "web", options), ""


class GitHubProvider(WebSearchProvider):
    id = "github"
    kind = "web"
    label = "GitHub repositories"
    description = "GitHub repository search API."
    groups = ("developer", "code")

    def build_url(self, query: str, options: dict) -> str:
        return _github_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "GitHub")
        entries = data.get("items")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            raw.append({"title": entry.get("full_name") or entry.get("name") or "",
                        "url": entry.get("html_url") or "",
                        "snippet": entry.get("description") or "",
                        "source": "GitHub",
                        "published": entry.get("updated_at") or "",
                        "date": _feed_date(entry.get("updated_at"))})
        return _normalise_list(raw, self.id, "web", options), ""


class GitHubIssuesProvider(WebSearchProvider):
    id = "github_issues"
    kind = "web"
    label = "GitHub issues"
    description = "GitHub issue and pull request search API."
    groups = ("developer", "code")

    def build_url(self, query: str, options: dict) -> str:
        return _github_issues_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "GitHub Issues")
        entries = data.get("items")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            repository = str(entry.get("repository_url") or "").rstrip("/").rsplit("/", 1)[-1]
            raw.append({"title": entry.get("title") or "",
                        "url": entry.get("html_url") or "",
                        "snippet": entry.get("body") or "",
                        "source": f"GitHub · {repository}" if repository else "GitHub issues",
                        "published": entry.get("updated_at") or "",
                        "date": _feed_date(entry.get("updated_at"))})
        return _normalise_list(raw, self.id, "web", options), ""


class CrossrefProvider(WebSearchProvider):
    id = "crossref"
    kind = "web"
    label = "Crossref"
    description = "Crossref scholarly work search."
    groups = ("academic", "science", "research")

    def build_url(self, query: str, options: dict) -> str:
        return _crossref_url(query, options)

    @staticmethod
    def _date(entry: dict) -> str:
        for key in ("published", "published-print", "published-online", "issued", "created"):
            value = entry.get(key)
            if not isinstance(value, dict):
                continue
            if value.get("date-time"):
                parsed = _feed_date(value.get("date-time"))
                if parsed:
                    return parsed
            parts = value.get("date-parts")
            if not isinstance(parts, list) or not parts or not isinstance(parts[0], list):
                continue
            bits = parts[0]
            try:
                year = int(bits[0])
                month = int(bits[1]) if len(bits) > 1 else 1
                day = int(bits[2]) if len(bits) > 2 else 1
            except (IndexError, TypeError, ValueError):
                continue
            if 1 <= month <= 12 and 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"
        return ""

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Crossref")
        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        entries = message.get("items")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            titles = entry.get("title") if isinstance(entry.get("title"), list) else []
            title = str(titles[0]) if titles else ""
            doi = str(entry.get("DOI") or "").strip()
            url = f"https://doi.org/{doi}" if doi else str(entry.get("URL") or "")
            containers = entry.get("container-title")
            source = (str(containers[0]) if isinstance(containers, list) and containers
                      else "Crossref")
            raw.append({"title": title, "url": url, "snippet": entry.get("abstract") or "",
                        "source": source, "date": self._date(entry)})
        return _normalise_list(raw, self.id, "web", options), ""


class OpenAlexProvider(WebSearchProvider):
    id = "openalex"
    kind = "web"
    label = "OpenAlex"
    description = "OpenAlex open scholarly index."
    groups = ("academic", "science", "research")

    def build_url(self, query: str, options: dict) -> str:
        return _openalex_url(query, options)

    @staticmethod
    def _abstract(index) -> str:
        if not isinstance(index, dict):
            return ""
        positions: list[tuple[int, str]] = []
        for word, places in index.items():
            if not isinstance(places, list):
                continue
            for place in places:
                if isinstance(place, int) and 0 <= place < 2_000:
                    positions.append((place, str(word)))
        positions.sort()
        return " ".join(word for _, word in positions[:140])[:MAX_SNIPPET_CHARS * 2]

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "OpenAlex")
        entries = data.get("results")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            doi = str(entry.get("doi") or "").strip()
            url = doi if _valid_url(doi) else str(entry.get("id") or "")
            location = entry.get("primary_location")
            location = location if isinstance(location, dict) else {}
            source_block = location.get("source")
            source = (str(source_block.get("display_name") or "")
                      if isinstance(source_block, dict) else "") or "OpenAlex"
            raw.append({"title": entry.get("display_name") or "", "url": url,
                        "snippet": self._abstract(entry.get("abstract_inverted_index")),
                        "source": source,
                        "date": _feed_date(entry.get("publication_date"))})
        return _normalise_list(raw, self.id, "web", options), ""


class PubMedProvider(WebSearchProvider):
    id = "pubmed"
    kind = "web"
    label = "PubMed"
    description = "PubMed biomedical literature search."
    groups = ("academic", "science", "medical", "research")

    def build_url(self, query: str, options: dict) -> str:
        return _pubmed_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "PubMed")
        result_block = data.get("esearchresult")
        result_block = result_block if isinstance(result_block, dict) else {}
        ids = result_block.get("idlist")
        raw: list[dict] = []
        for pmid in ids if isinstance(ids, list) else []:
            identifier = str(pmid or "").strip()
            if not identifier:
                continue
            raw.append({"title": f"PubMed {identifier}",
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{urllib.parse.quote(identifier)}/",
                        "source": "PubMed"})
        return _normalise_list(raw, self.id, "web", options), ""


class SemanticScholarProvider(WebSearchProvider):
    id = "semanticscholar"
    kind = "web"
    label = "Semantic Scholar"
    description = "Semantic Scholar paper search."
    groups = ("academic", "science", "research")

    def build_url(self, query: str, options: dict) -> str:
        return _semanticscholar_url(query, options)

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        data = _json_body(body, "Semantic Scholar")
        entries = data.get("data")
        raw: list[dict] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            raw.append({"title": entry.get("title") or "",
                        "url": entry.get("url") or "",
                        "snippet": entry.get("abstract") or "",
                        "source": entry.get("venue") or "Semantic Scholar"})
        return _normalise_list(raw, self.id, "web", options), ""


class _FeedProvider(WebSearchProvider):
    """Shared RSS/Atom provider behaviour for news and feed-backed web search."""

    kind = "news"

    def __init__(self, provider_id: str, label: str,
                 url_builder: Callable[[str, dict], str] | str, *, kind: str = "news",
                 groups: tuple[str, ...] = (), description: str = "",
                 query_filter: bool = False):
        self.id = provider_id
        self.label = label
        self.kind = kind
        self.groups = tuple(groups)
        self.description = description
        self.query_filter = query_filter
        self._url_builder = _static_url(url_builder) if isinstance(url_builder, str) else url_builder

    def build_url(self, query: str, options: dict) -> str:
        return self._url_builder(query, options)

    def fetch_feed(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = parse_feed(body, include_summary=bool(options.get("include_summary")))
        if query and self.query_filter:
            items = [item for item in items if _matches_query(item, query)]
            if not items:
                raise WebSearchError("no items matched the query")
        return items, title

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = self.fetch_feed(body, query, options)
        return _normalise_list(items, self.id, self.kind, options), title


class GoogleNewsProvider(_FeedProvider):
    def __init__(self):
        super().__init__("google_news", "Google News", _google_news_url,
                         groups=("core",),
                         description="Google News search RSS for the region and language.")


class BingNewsProvider(_FeedProvider):
    def __init__(self):
        super().__init__("bing_news", "Bing News", _bing_news_url,
                         groups=("core",), description="Bing News search RSS.")


class YahooNewsProvider(_FeedProvider):
    def __init__(self):
        super().__init__("yahoo_news", "Yahoo News", _yahoo_news_url,
                         groups=("core", "world"), description="Yahoo News search RSS.")


class MojeekWebProvider(_FeedProvider):
    def __init__(self):
        super().__init__("mojeek", "Mojeek", _mojeek_url, kind="web", groups=("core",),
                         description="Independent Mojeek web index RSS results.")


class ArxivProvider(_FeedProvider):
    def __init__(self):
        super().__init__("arxiv", "arXiv", _arxiv_url, kind="web",
                         groups=("academic", "science", "research"),
                         description="arXiv preprint search Atom feed.")

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = self.fetch_feed(body, query, options)
        for item in items:
            item["source"] = "arXiv"
        return _normalise_list(items, self.id, "web", options), title


class CustomFeedProvider(WebSearchProvider):
    id = "custom"
    kind = "news"
    label = "Custom feed"
    description = "Any public RSS or Atom feed URL."

    def __init__(self, url: str):
        self.url = str(url or "").strip()
        self.label = f"Custom feed ({_host(self.url) or 'feed'})"

    def build_url(self, query: str, options: dict) -> str:
        return self.url

    def fetch_feed(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = parse_feed(body, include_summary=bool(options.get("include_summary")))
        if query:
            items = [item for item in items if _matches_query(item, query)]
            if not items:
                raise WebSearchError("no items matched the query")
        return items, title

    def parse(self, body: str, query: str, options: dict) -> tuple[list[dict], str]:
        items, title = self.fetch_feed(body, query, options)
        return _normalise_list(items, self.id, "news", options), title


_NEWS_FEEDS: tuple[tuple[str, str, str, tuple[str, ...], str], ...] = (
    ("bbc", "BBC News", "https://feeds.bbci.co.uk/news/rss.xml", ("world", "general"),
     "BBC top stories."),
    ("bbc_world", "BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml", ("world",),
     "BBC world news."),
    ("bbc_tech", "BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml",
     ("tech",), "BBC technology news."),
    ("bbc_science", "BBC Science",
     "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml", ("science",),
     "BBC science and environment news."),
    ("bbc_hindi", "BBC Hindi", "https://feeds.bbci.co.uk/hindi/rss.xml", ("india", "hindi"),
     "BBC Hindi news."),
    ("cnn", "CNN", "https://rss.cnn.com/rss/edition.rss", ("world", "general"),
     "CNN top stories."),
    ("cnn_world", "CNN World", "https://rss.cnn.com/rss/edition_world.rss", ("world",),
     "CNN world news."),
    ("npr", "NPR", "https://feeds.npr.org/1001/rss.xml", ("world", "general"),
     "NPR news."),
    ("guardian", "The Guardian World", "https://www.theguardian.com/world/rss", ("world",),
     "The Guardian world news."),
    ("guardian_tech", "The Guardian Technology",
     "https://www.theguardian.com/technology/rss", ("tech",),
     "The Guardian technology news."),
    ("guardian_science", "The Guardian Science", "https://www.theguardian.com/science/rss",
     ("science",), "The Guardian science news."),
    ("aljazeera", "Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml",
     ("world", "middle_east"), "Al Jazeera news."),
    ("france24", "France 24", "https://www.france24.com/en/rss", ("world", "europe"),
     "France 24 English news."),
    ("dw", "Deutsche Welle", "https://rss.dw.com/rdf/rss-en-all", ("world", "europe"),
     "Deutsche Welle English news."),
    ("sky_news", "Sky News", "https://feeds.skynews.com/feeds/rss/home.xml",
     ("world", "europe"), "Sky News top stories."),
    ("cnbc", "CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html",
     ("business", "world"), "CNBC business and markets news."),
    ("techcrunch", "TechCrunch", "https://techcrunch.com/feed/", ("tech", "startups"),
     "TechCrunch startup and technology news."),
    ("the_verge", "The Verge", "https://www.theverge.com/rss/index.xml", ("tech",),
     "The Verge technology news."),
    ("wired", "Wired", "https://www.wired.com/feed/rss", ("tech",),
     "Wired technology news."),
    ("ars_technica", "Ars Technica", "https://feeds.arstechnica.com/arstechnica/index",
     ("tech",), "Ars Technica technology news."),
    ("mit_tech_review", "MIT Technology Review", "https://www.technologyreview.com/feed/",
     ("tech", "science"), "MIT Technology Review."),
    ("the_hindu", "The Hindu", "https://www.thehindu.com/news/feeder/default.rss",
     ("india",), "The Hindu latest news."),
    ("times_of_india", "The Times of India",
     "https://timesofindia.indiatimes.com/rssfeedstopstories.cms", ("india",),
     "Times of India top stories."),
    ("indian_express", "The Indian Express", "https://indianexpress.com/feed/", ("india",),
     "The Indian Express latest news."),
    ("ndtv", "NDTV", "https://feeds.feedburner.com/ndtvnews-top-stories", ("india",),
     "NDTV top stories."),
    ("hindustan_times", "Hindustan Times",
     "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml", ("india",),
     "Hindustan Times India news."),
    ("livemint", "Mint", "https://www.livemint.com/rss/news", ("india", "business"),
     "Mint business and markets news."),
    ("economic_times", "The Economic Times",
     "https://economictimes.indiatimes.com/rssfeedstopstories.cms", ("india", "business"),
     "The Economic Times top stories."),
    ("firstpost", "Firstpost", "https://www.firstpost.com/rss/india.xml", ("india",),
     "Firstpost India news."),
    ("reddit_news", "Reddit r/news", "https://www.reddit.com/r/news/.rss", ("world", "social"),
     "Reddit r/news feed."),
    ("sciencedaily", "ScienceDaily", "https://www.sciencedaily.com/rss/all.xml", ("science",),
     "ScienceDaily research news."),
    ("nasa", "NASA", "https://www.nasa.gov/feed/", ("science", "space"),
     "NASA news."),
    ("nature", "Nature", "https://www.nature.com/nature.rss", ("science",),
     "Nature research news."),
    ("espn", "ESPN", "https://www.espn.com/espn/rss/news", ("sports",),
     "ESPN sports news."),
)


def _builtin_providers() -> list[WebSearchProvider]:
    providers: list[WebSearchProvider] = [
        BingWebProvider(), DuckDuckGoProvider(), MojeekWebProvider(),
        WikipediaProvider(), HackerNewsProvider(),
        GoogleNewsProvider(), BingNewsProvider(), YahooNewsProvider(),
        RedditProvider(), StackExchangeProvider(), GitHubProvider(), GitHubIssuesProvider(),
        ArxivProvider(), CrossrefProvider(), OpenAlexProvider(), PubMedProvider(),
        SemanticScholarProvider(),
    ]
    providers.append(_FeedProvider("hnrss", "Hacker News RSS", _hnrss_url,
                                   groups=("tech", "developer", "social"),
                                   description="Hacker News front page or query RSS feed."))
    for provider_id, label, url, groups, description in _NEWS_FEEDS:
        providers.append(_FeedProvider(provider_id, label, url, groups=groups,
                                       description=description, query_filter=True))
    return providers


class WebSearchRegistry:
    """Ordered provider registry with an active provider, groups and metadata."""

    def __init__(self):
        self._providers: dict[str, WebSearchProvider] = {}
        self._active = ""

    def register_provider(self, provider: WebSearchProvider) -> None:
        self._providers[provider.id] = provider
        if not self._active:
            self._active = provider.id

    def unregister_provider(self, provider_id: str) -> None:
        self._providers.pop(provider_id, None)
        if self._active == provider_id:
            self._active = next(iter(self._providers), "")

    def providers(self, kind: str | None = None) -> list[WebSearchProvider]:
        values = list(self._providers.values())
        if kind in {"web", "news"}:
            values = [provider for provider in values if provider.kind == kind]
        return values

    def provider(self, provider_id: str) -> WebSearchProvider | None:
        return self._providers.get(str(provider_id or ""))

    def active_provider(self) -> WebSearchProvider | None:
        return self._providers.get(self._active)

    def groups(self) -> list[str]:
        names: list[str] = []
        for provider in self._providers.values():
            for group in getattr(provider, "groups", ()):
                if group not in names:
                    names.append(group)
        return names

    def group_providers(self, group: str,
                        kind: str | None = None) -> list[WebSearchProvider]:
        key = re.sub(r"[\s\-]+", "_", str(group or "").strip().lower())
        canonical = _GROUP_ALIASES.get(key, key)
        return [provider for provider in self._providers.values()
                if canonical in getattr(provider, "groups", ())
                and (kind is None or provider.kind == kind)]

    def describe(self) -> list[dict]:
        return [{
            "id": provider.id,
            "label": provider.label,
            "kind": provider.kind,
            "groups": list(getattr(provider, "groups", ())),
            "description": getattr(provider, "description", ""),
        } for provider in self._providers.values()]


def default_registry() -> WebSearchRegistry:
    """The built-in providers, in fallback order."""
    registry = WebSearchRegistry()
    for provider in _builtin_providers():
        registry.register_provider(provider)
    return registry


WEB_PROVIDERS = ("bing", "duckduckgo", "mojeek", "wikipedia", "hackernews")
NEWS_PROVIDERS = ("google_news", "bing_news", "yahoo_news")

_SOURCE_ALIASES = {
    "": "auto", "auto": "auto", "all": "all",
    "web": "web", "search": "web", "websearch": "web", "web_search": "web",
    "news": "news", "headlines": "news",
    "bing": "bing", "bingweb": "bing", "bing_web": "bing",
    "duckduckgo": "duckduckgo", "duck": "duckduckgo", "ddg": "duckduckgo",
    "mojeek": "mojeek",
    "wikipedia": "wikipedia", "wiki": "wikipedia", "wikipedia_search": "wikipedia",
    "hackernews": "hackernews", "hacker_news": "hackernews", "hn": "hackernews",
    "reddit": "reddit",
    "stackexchange": "stackexchange", "stack_exchange": "stackexchange",
    "stackoverflow": "stackexchange", "stack_overflow": "stackexchange",
    "github": "github", "github_repos": "github", "github_repositories": "github",
    "github_issues": "github_issues", "githubissues": "github_issues",
    "arxiv": "arxiv", "crossref": "crossref",
    "openalex": "openalex", "open_alex": "openalex",
    "pubmed": "pubmed",
    "semanticscholar": "semanticscholar", "semantic_scholar": "semanticscholar",
    "google": "google_news", "googlenews": "google_news",
    "google_news": "google_news",
    "bingnews": "bing_news", "bing_news": "bing_news",
    "yahoo": "yahoo_news", "yahoonews": "yahoo_news", "yahoo_news": "yahoo_news",
    "custom": "custom", "rss": "custom", "feed": "custom",
    "bbc": "bbc", "bbc_news": "bbc", "bbc_world": "bbc_world",
    "bbc_tech": "bbc_tech", "bbc_science": "bbc_science", "bbc_hindi": "bbc_hindi",
    "cnn": "cnn", "cnn_world": "cnn_world", "npr": "npr",
    "guardian": "guardian", "the_guardian": "guardian",
    "guardian_tech": "guardian_tech", "guardian_science": "guardian_science",
    "aljazeera": "aljazeera", "al_jazeera": "aljazeera",
    "france24": "france24", "france_24": "france24",
    "dw": "dw", "deutsche_welle": "dw",
    "sky": "sky_news", "sky_news": "sky_news",
    "cnbc": "cnbc", "techcrunch": "techcrunch",
    "the_verge": "the_verge", "verge": "the_verge", "wired": "wired",
    "ars_technica": "ars_technica", "arstechnica": "ars_technica",
    "mit_tech_review": "mit_tech_review", "technology_review": "mit_tech_review",
    "mit_technology_review": "mit_tech_review",
    "hnrss": "hnrss", "hn_rss": "hnrss",
    "the_hindu": "the_hindu", "hindu": "the_hindu",
    "times_of_india": "times_of_india", "toi": "times_of_india",
    "indian_express": "indian_express", "ndtv": "ndtv",
    "hindustan_times": "hindustan_times",
    "livemint": "livemint", "mint": "livemint",
    "economic_times": "economic_times", "firstpost": "firstpost",
    "reddit_news": "reddit_news", "redditnews": "reddit_news",
    "sciencedaily": "sciencedaily", "science_daily": "sciencedaily",
    "nasa": "nasa", "nature": "nature", "espn": "espn",
}
for _provider_id in (provider.id for provider in _builtin_providers()):
    _SOURCE_ALIASES.setdefault(_provider_id, _provider_id)

_GROUP_ALIASES = {
    "reference": "reference", "encyclopedia": "reference", "encyclopaedic": "reference",
    "developer": "developer", "dev": "developer", "programming": "developer",
    "programmer": "developer", "coding": "developer", "code": "developer",
    "software": "developer",
    "academic": "academic", "research": "academic", "paper": "academic",
    "papers": "academic", "scholar": "academic", "scholarly": "academic",
    "science": "science", "scientific": "science", "stem": "science",
    "social": "social", "community": "social",
    "india": "india", "indian": "india", "india_news": "india",
    "indianews": "india", "bharat": "india",
    "world": "world", "world_news": "world", "worldnews": "world",
    "global": "world", "international": "world",
    "tech": "tech", "technology": "tech", "tech_news": "tech", "technews": "tech",
    "business": "business", "finance": "business", "financial": "business",
    "markets": "business",
    "sports": "sports", "sport": "sports",
    "general": "general", "top": "general", "top_stories": "general",
    "startups": "startups", "startup": "startups",
    "europe": "europe", "middle_east": "middle_east", "mideast": "middle_east",
    "space": "space", "medical": "medical", "health": "medical", "hindi": "hindi",
}
_GROUP_VALUES = frozenset(_GROUP_ALIASES.values())
_GROUP_LABELS = {
    "core": "Core default providers",
    "reference": "Reference & encyclopedia",
    "developer": "Developer & code search",
    "academic": "Academic papers & research",
    "science": "Science & research",
    "social": "Social & community",
    "india": "India news",
    "world": "World news",
    "tech": "Technology news",
    "business": "Business & finance",
    "sports": "Sports",
    "general": "General top stories",
    "startups": "Startups",
    "europe": "Europe news",
    "middle_east": "Middle East news",
    "space": "Space news",
    "medical": "Medical & health",
    "hindi": "Hindi news",
}
_SCOPE_ALIASES = {
    "": "auto", "auto": "auto", "all": "all", "both": "all",
    "web": "web", "search": "web", "news": "news", "headlines": "news",
}


def provider_catalog() -> list[dict]:
    """Every built-in provider's id, label, kind, groups and description."""
    return default_registry().describe()


def search_source_options() -> list[list[str]]:
    """Selectable ``source`` choices: auto, scopes, provider groups and providers."""
    registry = default_registry()
    options: list[list[str]] = [
        ["auto", "Auto (web + news fallback)"],
        ["web", "Web (" + ", ".join(
            provider.label for provider in registry.providers("web")
            if provider.id in WEB_PROVIDERS) + ")"],
        ["news", "News (" + ", ".join(
            provider.label for provider in registry.providers("news")
            if provider.id in NEWS_PROVIDERS) + ")"],
    ]
    for raw_group in registry.groups():
        group = _GROUP_ALIASES.get(raw_group, raw_group)
        label = _GROUP_LABELS.get(group, group.replace("_", " ").title())
        options.append([group, f"{label} (group)"])
    for provider in registry.providers():
        options.append([provider.id, f"{provider.label} ({provider.kind})"])
    options.append(["custom", "Custom feed (RSS/Atom URL)"])
    seen: set[str] = set()
    unique: list[list[str]] = []
    for value, label in options:
        if value in seen:
            continue
        seen.add(value)
        unique.append([value, label])
    return unique


def _normalise_source(value) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "auto"
    parts = [re.sub(r"[\s\-]+", "_", part).strip("_")
             for part in re.split(r"[,+]+", raw)]
    tokens = [part for part in parts if part]
    if not tokens:
        return "auto"
    resolved: list[str] = []
    for token in tokens:
        canonical = _SOURCE_ALIASES.get(token)
        if canonical is None:
            canonical = _GROUP_ALIASES.get(token)
        if canonical is None:
            raise WebSearchError(
                f"Unknown search source {value!r}. Use auto, all, web, news, a provider id "
                "(for example wikipedia, hackernews, arxiv, bbc, the_hindu), a group "
                "(for example india, world, tech, academic, developer) or a "
                "comma-separated list of those.")
        resolved.append(canonical)
    unique = list(dict.fromkeys(resolved))
    return "+".join(unique) if len(unique) > 1 else unique[0]


def _normalise_scope(value) -> str:
    key = str(value or "").strip().lower()
    scope = _SCOPE_ALIASES.get(key)
    if scope is None:
        raise WebSearchError("scope must be auto, all, web or news")
    return scope


def _search_options(params: dict, *, default_summary: bool, legacy: bool = False) -> dict:
    query = " ".join(str(params.get("query") or params.get("q")
                           or params.get("input") or "").split())[:MAX_QUERY_CHARS]
    source_raw = params.get("source", params.get("provider", "auto"))
    if legacy:
        source = str(source_raw or "auto").strip().lower()
        if source not in {"auto", "google", "bing"}:
            source = "auto"
        scope = "news"
    else:
        source = _normalise_source(source_raw)
        scope = _normalise_scope(params.get("scope", params.get("kind", "auto")))
    limit_value = _number(params.get("limit"), DEFAULT_LIMIT, 1, MAX_LIMIT)
    timeout_value = _number(params.get("timeout"), DEFAULT_TIMEOUT, 1.0, MAX_TIMEOUT)
    return {
        "query": query,
        "url": str(params.get("url") or params.get("feed_url") or "").strip(),
        "source": source,
        "scope": scope,
        "region": str(params.get("region") or "").strip().upper(),
        "language": str(params.get("language") or "en").strip().lower() or "en",
        "limit": int(limit_value),
        "date": str(params.get("date") or "").strip(),
        "include_summary": _flag(params.get("include_summary"), default_summary),
        "timeout": float(timeout_value),
        "allow_private": _flag(params.get("allow_private"), False),
    }


def _expand_source_token(token: str, registry: WebSearchRegistry,
                         url: str) -> list[WebSearchProvider]:
    """Resolve one source token to providers, expanding default and group aliases."""
    if token == "web":
        return [provider for pid in WEB_PROVIDERS
                if (provider := registry.provider(pid)) is not None]
    if token == "news":
        ids = (["custom"] if url else []) + list(NEWS_PROVIDERS)
        return [provider for pid in ids
                if (provider := registry.provider(pid)) is not None]
    provider = registry.provider(token)
    if provider is not None:
        return [provider]
    if token == "custom":
        if not url:
            raise WebSearchError("source=custom needs a feed url")
        return []
    if token in _GROUP_VALUES:
        members = registry.group_providers(token)
        if members:
            return members
    raise WebSearchError(f"Unknown search source {token!r}")


def _search_chains(source: str, scope: str, url: str,
                   registry: WebSearchRegistry) -> list[list[str]]:
    """Provider chains to try, grouped by family; one success per group is kept."""
    news_chain = (["custom"] if url else []) + list(NEWS_PROVIDERS)
    if source in {"auto", "all"}:
        effective = "all" if source == "all" and scope == "auto" else scope
        if effective == "web":
            return [list(WEB_PROVIDERS)]
        if effective == "news":
            return [news_chain]
        return [list(WEB_PROVIDERS), news_chain]
    if source == "web":
        return [list(WEB_PROVIDERS)]
    if source == "news":
        return [news_chain]
    if source == "custom":
        if not url:
            raise WebSearchError("source=custom needs a feed url")
        return [["custom"]]
    if "+" in source:
        web_chain: list[str] = []
        news_ids: list[str] = []
        for token in source.split("+"):
            if token in {"auto", "all"}:
                raise WebSearchError(
                    "A comma-separated source list names providers, groups or scopes "
                    "(web, news) only; use source=auto on its own instead.")
            for provider in _expand_source_token(token, registry, url):
                target = web_chain if provider.kind == "web" else news_ids
                if provider.id not in target:
                    target.append(provider.id)
        chains = [chain for chain in (web_chain, news_ids) if chain]
        if not chains:
            raise WebSearchError(f"No providers matched search source {source!r}")
        return chains
    provider = registry.provider(source)
    if provider is not None:
        return [[provider.id]]
    if source in _GROUP_VALUES:
        members = registry.group_providers(source)
        if scope in {"web", "news"}:
            members = [member for member in members if member.kind == scope]
        web_chain = [member.id for member in members if member.kind == "web"]
        news_ids = [member.id for member in members if member.kind == "news"]
        chains = [chain for chain in (web_chain, news_ids) if chain]
        if not chains:
            raise WebSearchError(
                f"No {scope} providers are registered for search group {source!r}; "
                "choose another group or scope.")
        return chains
    raise WebSearchError(f"Unknown search source {source!r}")


def _check_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled.is_set():
        raise WebSearchError("Ability cancelled")


def _provider_fetch(provider: WebSearchProvider, query: str, options: dict,
                    fetcher: Callable[[str, float, bool], dict], cancelled) -> tuple[list[dict], str]:
    _check_cancelled(cancelled)
    url = provider.build_url(query, options)
    try:
        fetched = fetcher(url, options["timeout"], options["allow_private"])
    except Exception as failure:  # noqa: BLE001 - provider errors become fallback notes
        _check_cancelled(cancelled)
        raise WebSearchError(str(failure) or type(failure).__name__) from failure
    _check_cancelled(cancelled)
    if not isinstance(fetched, dict):
        raise WebSearchError("HTTP request returned an unexpected result")
    if fetched.get("ok") is False:
        detail = fetched.get("error") or fetched.get("status") or "HTTP request failed"
        raise WebSearchError(str(detail))
    body = str(fetched.get("body") or fetched.get("text") or "")
    if not body.strip():
        raise WebSearchError("empty body")
    results, title = provider.parse(body, query, options)
    _check_cancelled(cancelled)
    return results, title


def _canonical_url(url: str) -> str:
    try:
        parts = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return str(url or "").strip().lower()
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/") or "/"
    query = parts.query
    # Drop common tracking parameters without discarding meaningful queries.
    if query:
        kept = []
        for key, value in urllib.parse.parse_qsl(query, keep_blank_values=True):
            if key.lower().startswith(("utm_", "fbclid", "gclid")):
                continue
            kept.append((key, value))
        query = urllib.parse.urlencode(kept)
    return urllib.parse.urlunsplit((parts.scheme.lower(), host, path, query, ""))


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title or "").lower())[:120]


def _merge_results(groups: list[list[dict]]) -> list[dict]:
    merged: list[dict] = []
    by_url: dict[str, dict] = {}
    by_title: dict[str, dict] = {}
    for group in groups:
        for item in group:
            if not isinstance(item, dict) or not _valid_url(item.get("url")):
                continue
            url_key = _canonical_url(item["url"])
            title_key = _title_key(item.get("title"))
            existing = by_url.get(url_key) or (by_title.get(title_key) if title_key else None)
            if existing is not None:
                if item.get("kind") == "news" and existing.get("kind") == "web":
                    existing["kind"] = "news"
                    if item.get("source"):
                        existing["source"] = item["source"]
                for key in ("snippet", "source", "published", "date"):
                    if not existing.get(key) and item.get(key):
                        existing[key] = item[key]
                continue
            record = dict(item)
            merged.append(record)
            by_url[url_key] = record
            if title_key:
                by_title[title_key] = record
    return merged


def _finalise_results(results: list[dict], options: dict, *,
                      used: list[str], tried: list[str], failures: list[str],
                      feed_title: str = "") -> dict:
    requested_date = options["date"]
    dated = [item for item in results if item.get("date")]
    dates: dict[str, int] = {}
    for item in dated:
        dates[item["date"]] = dates.get(item["date"], 0) + 1
    latest_date = max(dates, default="")
    date_matched = None
    notes = []
    if requested_date:
        if dated:
            matched = [item for item in dated if item.get("date") == requested_date]
            date_matched = bool(matched)
            results = matched if matched else dated
            if not matched:
                notes.append(
                    f"No items dated {requested_date}; the newest available item is "
                    f"{latest_date or 'undated'}. Returned the newest items instead; "
                    "state the date mismatch in the answer.")
        else:
            date_matched = False
            notes.append(
                f"No dated items were returned for {requested_date}; state the date "
                "mismatch in the answer.")
    if failures and results:
        notes.append("Some providers were unavailable: " + "; ".join(failures) + ".")
    available = len(results)
    limited = results[:options["limit"]]
    return {
        "ok": True,
        "query": options["query"],
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "source_used": used[0] if used else "",
        "providers_used": used,
        "providers_tried": tried,
        "fallbacks": failures,
        "feed_title": feed_title,
        "results": limited,
        "count": len(limited),
        "total": available,
        "truncated": len(limited) < available,
        "requested_date": requested_date,
        "date_matched": date_matched,
        "latest_date": latest_date,
        "dates": dict(sorted(dates.items(), reverse=True)[:10]),
        "note": " ".join(notes),
    }


def run_web_search(params: dict, fetcher: Callable[[str, float, bool], dict], *,
                   registry: WebSearchRegistry | None = None,
                   dry_run: bool = False, cancelled=None) -> dict:
    """Search the web and/or news through the provider registry.

    ``fetcher(url, timeout, allow_private)`` returns the same dict as
    ``http.fetch``.  Each family (web, news) tries its providers in order until
    one returns results.  Partial success is returned with a note instead of
    hiding the results that did arrive; total failure raises WebSearchError.
    """
    options = _search_options(params, default_summary=True)
    query = options["query"]
    if not query:
        raise WebSearchError(
            "web.search needs a query (for example: 'latest AI news in India')")
    registry = registry or default_registry()
    if options["url"]:
        registry = _with_custom_provider(registry, options["url"])
    chains = _search_chains(options["source"], options["scope"], options["url"], registry)
    if dry_run:
        urls = []
        providers = []
        for chain in chains:
            for provider_id in chain:
                provider = registry.provider(provider_id)
                if provider is None:
                    continue
                providers.append(provider_id)
                urls.append(provider.build_url(query, options))
        return {
            "ok": True, "dry_run": True, "query": query,
            "url": urls[0] if urls else "",
            "urls_tried": urls, "providers": providers,
            "source": options["source"], "scope": options["scope"],
            "region": options["region"], "requested_date": options["date"],
            "date_matched": None, "results": [], "count": 0, "total": 0,
            "truncated": False, "note": "Web search skipped in test mode",
        }
    groups: list[list[dict]] = []
    used: list[str] = []
    tried: list[str] = []
    failures: list[str] = []
    feed_titles: list[str] = []
    for chain in chains:
        for provider_id in chain:
            provider = registry.provider(provider_id)
            if provider is None:
                failures.append(f"{provider_id}: provider is not available")
                continue
            tried.append(provider_id)
            try:
                results, title = _provider_fetch(provider, query, options,
                                                 fetcher, cancelled)
            except WebSearchError as failure:
                failures.append(f"{provider_id}: {failure}")
                continue
            if not results:
                failures.append(f"{provider_id}: no results")
                continue
            groups.append(results)
            used.append(provider_id)
            if title:
                feed_titles.append(title)
            break
    results = _merge_results(groups)
    if not results:
        detail = "; ".join(failures) or "no providers were tried"
        raise WebSearchError(
            f"No web search results for {query!r}. Tried {detail}. "
            "Try a different source, scope or query.")
    return _finalise_results(
        results, options, used=used, tried=tried, failures=failures,
        feed_title=feed_titles[0] if feed_titles else "")


def _with_custom_provider(registry: WebSearchRegistry, url: str) -> WebSearchRegistry:
    """A shallow copy with the request's custom feed registered, without mutating global state."""
    copy = WebSearchRegistry()
    for provider in registry.providers():
        copy.register_provider(provider)
    copy.register_provider(CustomFeedProvider(url))
    return copy


def run_news_headlines(params: dict, fetcher: Callable[[str, float, bool], dict], *,
                       dry_run: bool = False, cancelled=None) -> dict:
    """Compatibility path for ``news.headlines`` over the shared news providers.

    Preserves the historical result shape and fallback labels (google, bing,
    custom) so existing agents and callers keep working unchanged.
    """
    options = _search_options(params, default_summary=False, legacy=True)
    query = options["query"]
    url = options["url"]
    source = options["source"]
    region = options["region"]
    limit = options["limit"]
    requested_date = options["date"]
    include_summary = options["include_summary"]
    timeout = options["timeout"]
    registry = default_registry()
    google = registry.provider("google_news")
    bing = registry.provider("bing_news")
    custom = CustomFeedProvider(url) if url else None

    def candidate(provider, name: str) -> tuple[str, str, WebSearchProvider]:
        return provider.build_url(query if name != "custom" else "", options), name, provider

    if url:
        candidates = [candidate(custom, "custom")]
        if source == "auto" and query:
            candidates.extend([candidate(google, "google"), candidate(bing, "bing")])
    elif source == "bing":
        if not query:
            raise WebSearchError("news.headlines with source=bing needs a query")
        candidates = [candidate(bing, "bing")]
    elif source == "google":
        candidates = [candidate(google, "google")]
    else:
        candidates = [candidate(google, "google")]
        if query:
            candidates.append(candidate(bing, "bing"))
    if dry_run:
        return {
            "dry_run": True, "url": candidates[0][0],
            "urls_tried": [item[0] for item in candidates],
            "source": source, "query": query, "region": region,
            "requested_date": requested_date, "date_matched": None,
            "items": [], "count": 0, "total": 0, "truncated": False,
            "note": "News feed skipped in test mode",
        }

    items: list[dict] = []
    feed_title = ""
    used_url = candidates[0][0]
    used_source = candidates[0][1]
    failures: list[str] = []
    for candidate_url, name, provider in candidates:
        _check_cancelled(cancelled)
        try:
            fetched = fetcher(candidate_url, timeout, options["allow_private"])
            _check_cancelled(cancelled)
            if not isinstance(fetched, dict):
                raise WebSearchError("HTTP request returned an unexpected result")
            if fetched.get("ok") is False:
                raise WebSearchError(str(fetched.get("error") or fetched.get("status")
                                         or "HTTP request failed"))
            raw = str(fetched.get("body") or "")
            if not raw.strip():
                raise WebSearchError("empty body")
            feed_options = dict(options)
            feed_options["include_summary"] = include_summary
            parsed, title = provider.fetch_feed(raw, query if name == "custom" else "",
                                                feed_options)
            if parsed:
                items = parsed
                feed_title = title
                used_url, used_source = candidate_url, name
                break
            failures.append(f"{name}: no items")
        except Exception as failure:  # noqa: BLE001 - collect provider failure for fallback
            _check_cancelled(cancelled)
            failures.append(
                f"{name}: {failure if isinstance(failure, WebSearchError) else str(failure) or type(failure).__name__}")
    if not items:
        raise WebSearchError("No news items returned; "
                             + "; ".join(failures or ["empty feed"]))

    total = len(items)
    dates: dict[str, int] = {}
    for item in items:
        if item.get("date"):
            dates[item["date"]] = dates.get(item["date"], 0) + 1
    latest_date = max(dates, default="")
    date_matched = None
    note = ""
    if requested_date:
        matched = [item for item in items if item.get("date") == requested_date]
        date_matched = bool(matched)
        if matched:
            items = matched
        else:
            note = (f"No items dated {requested_date}; the newest available item is "
                    f"{latest_date or 'undated'}. Returned the newest items instead; "
                    "state the date mismatch in the answer.")
    available = len(items)
    items = items[:limit]
    return {
        "ok": True, "as_of": datetime.now(timezone.utc).date().isoformat(),
        "url": used_url, "urls_tried": [item[0] for item in candidates],
        "source_used": used_source, "feed_title": feed_title,
        "query": query, "region": region,
        "requested_date": requested_date, "date_matched": date_matched,
        "latest_date": latest_date, "dates": dict(sorted(dates.items(), reverse=True)[:10]),
        "items": items, "count": len(items), "total": total,
        "truncated": len(items) < available, "note": note,
        "fallbacks": failures,
    }
