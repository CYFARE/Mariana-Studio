"""Unified web/news search providers, groups, fallbacks and ability integration."""

from __future__ import annotations

import json
import threading
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime

import pytest

from mariana.agents import web_search
from mariana.agents.aml import ABILITY_TYPES, AML_VERSION
from mariana.agents.permissions import DENY, check_permission
from mariana.agents.tools import (
    ToolError, execute_ability, missing_required_arguments,
    normalise_tool_arguments,
)
from mariana.agents.web_search import WebSearchError, run_web_search
from tests.helpers import mock_provider, serving

WEB_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Bing web</title>
<item><title>Example story</title><link>https://example.com/story</link>
<description>First snippet with <b>markup</b>.</description></item>
<item><title>Another story</title><link>https://example.org/other</link>
<description>Second snippet.</description></item>
</channel></rss>"""

NEWS_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>India Daily</title>
<item><title>Budget passes after debate</title><link>https://example.com/story</link>
<source>The Hindu</source><pubDate>Thu, 20 Nov 2026 05:00:00 GMT</pubDate>
<description><![CDATA[<p>The budget passed after a long debate.</p>]]></description></item>
<item><title>Rain expected in the north</title><link>https://example.com/weather</link>
<source>BBC News</source><pubDate>Sat, 21 Nov 2026 06:00:00 GMT</pubDate>
<description>Light rain is expected.</description></item>
</channel></rss>"""

DDG_JSON = json.dumps({
    "Heading": "Example",
    "AbstractText": "An abstract answer.",
    "AbstractURL": "https://example.com/story",
    "Results": [{"Text": "Docs page", "FirstURL": "https://docs.example.org/guide"}],
    "RelatedTopics": [{"Text": "Topic title - Topic details",
                       "FirstURL": "https://topic.example.com/"}],
})

OTHER_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Other feed</title>
<item><title>Domain story</title><link>https://news.example.net/item</link>
<description>A story on the allowed domain.</description></item>
</channel></rss>"""

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>arXiv Query</title>
<entry>
<id>http://arxiv.org/abs/2611.00001v1</id>
<updated>2026-11-20T10:00:00Z</updated>
<published>2026-11-19T10:00:00Z</published>
<title>Quantum preprints</title>
<summary>A new preprint about qubits.</summary>
<link rel="alternate" type="text/html" href="https://arxiv.org/abs/2611.00001"/>
</entry>
</feed>"""

ATOM_WITH_URN_ID = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>The Verge</title>
<entry>
<id>urn:uuid:not-a-web-url</id>
<link rel="enclosure" href="https://example.com/enclosure.mp3"/>
<link rel="alternate" href="https://example.com/atom-story"/>
<title>Atom story</title>
<updated>2026-11-22T09:00:00Z</updated>
<summary>Story summary.</summary>
</entry>
</feed>"""

EXPECTED_PROVIDER_IDS = [
    "bing", "duckduckgo", "mojeek", "wikipedia", "hackernews",
    "google_news", "bing_news", "yahoo_news",
    "reddit", "stackexchange", "github", "github_issues", "arxiv",
    "crossref", "openalex", "pubmed", "semanticscholar",
    "hnrss", "bbc", "bbc_world", "bbc_tech", "bbc_science", "bbc_hindi",
    "cnn", "cnn_world", "npr", "guardian", "guardian_tech", "guardian_science",
    "aljazeera", "france24", "dw", "sky_news", "cnbc", "techcrunch",
    "the_verge", "wired", "ars_technica", "mit_tech_review",
    "the_hindu", "times_of_india", "indian_express", "ndtv",
    "hindustan_times", "livemint", "economic_times", "firstpost",
    "reddit_news", "sciencedaily", "nasa", "nature", "espn",
]


def fetcher_for(routes):
    """A fake fetcher keyed by a URL substring, recording every call."""
    calls = []

    def fetch(url, timeout, allow_private):
        calls.append((url, timeout, allow_private))
        for marker, response in routes:
            if marker in url:
                if isinstance(response, Exception):
                    raise response
                if callable(response):
                    return response(url)
                return response
        return {"ok": False, "status": 404, "error": f"not mocked: {url}"}

    return fetch, calls


def test_registry_tracks_the_active_provider_and_unregisters_cleanly():
    registry = web_search.default_registry()
    assert [item.id for item in registry.providers()] == EXPECTED_PROVIDER_IDS
    assert len(registry.providers()) == 52
    assert registry.active_provider().id == "bing"
    assert [item.id for item in registry.providers("news")][:3] == [
        "google_news", "bing_news", "yahoo_news"]
    assert all(item.kind == "web" for item in registry.providers("web"))
    registry.unregister_provider("bing")
    assert registry.active_provider().id == "duckduckgo"
    for provider_id in list(EXPECTED_PROVIDER_IDS[1:]):
        registry.unregister_provider(provider_id)
    assert registry.active_provider() is None


def test_provider_catalog_publishes_metadata_groups_and_source_options():
    catalog = web_search.provider_catalog()
    assert len(catalog) == 52
    assert len({item["id"] for item in catalog}) == 52
    for item in catalog:
        assert item["kind"] in {"web", "news"}
        assert item["label"] and item["description"]
        assert item["groups"]
    by_id = {item["id"]: item for item in catalog}
    assert {"academic", "science", "research"} <= set(by_id["arxiv"]["groups"])
    assert {"core", "developer", "social"} <= set(by_id["hackernews"]["groups"])
    assert "reference" in by_id["wikipedia"]["groups"]
    assert "india" in by_id["the_hindu"]["groups"]
    assert "world" in by_id["bbc"]["groups"]
    assert "business" in by_id["economic_times"]["groups"]
    assert "sports" in by_id["espn"]["groups"]

    options = web_search.search_source_options()
    values = [value for value, _label in options]
    assert len(values) == len(set(values))
    assert len(options) == len(values)
    assert all(label for _value, label in options)
    assert {"auto", "web", "news", "custom", "bing", "wikipedia", "arxiv",
            "the_hindu", "bbc", "india", "world", "tech", "academic",
            "developer", "science", "business", "sports"} <= set(values)
    labels = dict(options)
    assert "Stack Overflow" in labels["stackexchange"]
    assert "India news" in labels["india"]


def test_web_search_merges_web_and_news_and_deduplicates_by_url():
    fetch, calls = fetcher_for([
        ("bing.com/search", {"ok": True, "body": WEB_RSS.decode("utf-8")}),
        ("news.google.com/rss", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search(
        {"query": "budget", "region": "IN", "language": "en", "limit": 10}, fetch)
    assert result["ok"] is True
    assert result["providers_used"] == ["bing", "google_news"]
    assert result["fallbacks"] == []
    # The duplicate example.com/story keeps one entry and gains the news metadata.
    assert result["count"] == 3 and result["total"] == 3
    titles = [item["title"] for item in result["results"]]
    assert titles == ["Example story", "Another story", "Rain expected in the north"]
    merged = result["results"][0]
    assert merged["kind"] == "news" and merged["date"] == "2026-11-20"
    assert merged["source"] == "The Hindu"
    assert result["results"][1]["kind"] == "web"
    assert result["results"][1]["provider"] == "bing"
    assert "markup" in result["results"][0]["snippet"]
    assert calls and all("/search" in url or "news.google.com" in url for url, _, _ in calls)
    assert all(timeout == 15.0 and allow_private is False for _, timeout, allow_private in calls)


def test_web_provider_failure_falls_back_and_reports_the_attempt():
    fetch, calls = fetcher_for([
        ("bing.com/search", {"ok": False, "status": 503, "error": "HTTP 503"}),
        ("api.duckduckgo.com", {"ok": True, "body": DDG_JSON}),
    ])
    result = run_web_search({"query": "example", "scope": "web"}, fetch)
    assert result["providers_used"] == ["duckduckgo"]
    assert result["fallbacks"] == ["bing: HTTP 503"]
    assert "Some providers were unavailable" in result["note"]
    assert result["results"][0]["provider"] == "duckduckgo"
    assert result["results"][0]["url"] == "https://example.com/story"
    assert len(calls) == 2 and "bing.com" in calls[0][0] and "duckduckgo.com" in calls[1][0]
    assert result["results"][1]["title"] == "Docs page"


def test_web_fallback_chain_covers_mojeek_after_bing_and_duckduckgo_fail():
    fetch, calls = fetcher_for([
        ("bing.com/search", {"ok": False, "status": 503, "error": "HTTP 503"}),
        ("api.duckduckgo.com", {"ok": True, "body": "not json"}),
        ("mojeek.com/search", {"ok": True, "body": WEB_RSS.decode("utf-8")}),
    ])
    result = run_web_search({"query": "example", "scope": "web"}, fetch)
    assert result["providers_used"] == ["mojeek"]
    assert result["fallbacks"] == ["bing: HTTP 503", "duckduckgo: not valid DuckDuckGo JSON"]
    assert result["results"][0]["provider"] == "mojeek"
    assert len(calls) == 3
    assert "bing.com/search" in calls[0][0]
    assert "api.duckduckgo.com" in calls[1][0]
    assert "mojeek.com/search" in calls[2][0] and "fmt=rss" in calls[2][0]


def test_news_scope_falls_back_from_google_to_bing_news():
    fetch, _ = fetcher_for([
        ("news.google.com", {"ok": True, "body": "<html>not a feed</html>"}),
        ("bing.com/news", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search({"query": "budget", "scope": "news"}, fetch)
    assert result["providers_used"] == ["bing_news"]
    assert result["fallbacks"] and result["fallbacks"][0].startswith("google_news:")
    assert result["results"][0]["kind"] == "news"
    assert result["results"][0]["url"] == "https://example.com/story"


def test_news_fallback_chain_covers_yahoo_news():
    fetch, calls = fetcher_for([
        ("news.google.com", {"ok": False, "status": 503, "error": "HTTP 503"}),
        ("bing.com/news", {"ok": False, "status": 429, "error": "HTTP 429"}),
        ("news.search.yahoo.com", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search({"query": "budget", "scope": "news"}, fetch)
    assert result["providers_used"] == ["yahoo_news"]
    assert result["providers_tried"] == ["google_news", "bing_news", "yahoo_news"]
    assert result["fallbacks"] == ["google_news: HTTP 503", "bing_news: HTTP 429"]
    assert len(calls) == 3 and "news.search.yahoo.com/rss" in calls[2][0]
    assert "p=budget" in calls[2][0]


def test_total_provider_failure_has_an_actionable_error():
    fetch, _ = fetcher_for([
        ("bing.com/search", {"ok": False, "status": 503, "error": "HTTP 503"}),
        ("api.duckduckgo.com", RuntimeError("blocked")),
        ("news.google.com", {"ok": False, "status": 429, "error": "HTTP 429"}),
        ("bing.com/news", {"ok": True, "body": ""}),
    ])
    with pytest.raises(WebSearchError, match="No web search results") as error:
        run_web_search({"query": "budget"}, fetch)
    text = str(error.value)
    assert "bing: HTTP 503" in text and "duckduckgo: blocked" in text
    assert "google_news: HTTP 429" in text and "bing_news: empty body" in text
    assert "Try a different source, scope or query." in text


def test_dry_run_plans_every_default_provider_without_fetching():
    def illegal(*_args):
        raise AssertionError("dry run must not fetch")

    result = run_web_search(
        {"query": "India news", "region": "IN", "language": "en"}, illegal, dry_run=True)
    assert result["dry_run"] is True and result["results"] == []
    assert result["providers"] == [
        "bing", "duckduckgo", "mojeek", "wikipedia", "hackernews",
        "google_news", "bing_news", "yahoo_news",
    ]
    assert "format=RSS" in result["urls_tried"][0]
    assert "fmt=rss" in result["urls_tried"][2]
    assert "hi" not in result["urls_tried"][3]  # language en selects en.wikipedia.org
    assert "en.wikipedia.org" in result["urls_tried"][3]
    assert "hn.algolia.com" in result["urls_tried"][4]
    assert "news.google.com/rss/search" in result["urls_tried"][5]
    assert "q=India+news" in result["urls_tried"][5]
    assert "gl=IN" in result["urls_tried"][5] and "ceid=IN:en" in result["urls_tried"][5]
    assert "bing.com/news" in result["urls_tried"][6]
    assert "news.search.yahoo.com" in result["urls_tried"][7]

    with pytest.raises(WebSearchError, match="needs a query"):
        run_web_search({"query": ""}, illegal, dry_run=True)


def test_date_filter_returns_the_newest_items_with_a_mismatch_note():
    fetch, _ = fetcher_for([
        ("news.google.com", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search(
        {"query": "budget", "scope": "news", "date": "2026-11-30"}, fetch)
    assert result["date_matched"] is False
    assert result["latest_date"] == "2026-11-21"
    assert result["count"] == 2
    assert "No items dated 2026-11-30" in result["note"]


def test_custom_feed_filters_by_query_and_reports_no_matches():
    fetch, _ = fetcher_for([
        ("feeds.example/india.xml", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search({
        "query": "budget", "url": "https://feeds.example/india.xml", "source": "custom",
    }, fetch)
    assert result["providers_used"] == ["custom"]
    assert result["count"] == 1 and result["results"][0]["title"].startswith("Budget")

    with pytest.raises(WebSearchError, match="no items matched the query"):
        run_web_search({
            "query": "unrelated", "url": "https://feeds.example/india.xml",
            "source": "custom", "scope": "news",
        }, fetch)


def test_cancellation_stops_before_and_after_a_fetch():
    cancelled = threading.Event()
    cancelled.set()
    fetch, calls = fetcher_for([])
    with pytest.raises(WebSearchError, match="cancelled"):
        run_web_search({"query": "search"}, fetch, cancelled=cancelled)
    assert calls == []


def test_web_search_ability_uses_the_guarded_http_fetcher_and_normalises_inputs(tmp_path):
    provider = mock_provider({
        ("GET", "/feed.xml"): lambda handler, payload: (
            200, NEWS_RSS, {"Content-Type": "application/rss+xml"}),
    })
    with serving(provider) as base:
        result = execute_ability(
            {"id": "search", "type": "web.search", "config": {"allow_private": True}},
            {"query": "budget", "url": base + "/feed.xml", "source": "custom"},
            {"agent": {"id": "test"}}, tmp_path,
        )
    assert result["type"] == "web.search" and result["ok"] is True
    assert result["providers_used"] == ["custom"]
    assert result["results"][0]["title"] == "Budget passes after debate"
    assert result["results"][0]["source"] == "The Hindu"
    assert result["results"][0]["date"] == "2026-11-20"
    assert result["results"][0]["snippet"]

    normalised = normalise_tool_arguments("web.search", {
        "q": "budget news", "provider": "news", "kind": "web",
        "snippets": "false", "count": "5", "seconds": 20,
    })
    assert normalised["query"] == "budget news"
    assert normalised["source"] == "news" and normalised["scope"] == "web"
    assert normalised["include_summary"] is False
    assert normalised["limit"] == 5 and normalised["timeout"] == 20


def test_web_search_is_published_in_aml_1_26():
    assert AML_VERSION == "1.27"
    meta = ABILITY_TYPES["web.search"]
    assert meta["config"]["include_summary"] is True
    assert meta["config"]["region"] == "IN"
    assert meta["config"]["fetch_pages"] == 0
    assert meta["config"]["max_page_chars"] == 4000
    keys = {field["key"] for field in meta["params"]}
    assert {"query", "scope", "source", "url", "region", "language", "limit",
            "date", "since", "until", "recency", "domains", "exclude_domains",
            "offset", "sort", "max_per_domain", "fetch_pages", "max_page_chars",
            "include_summary", "timeout"} <= keys
    source = next(field for field in meta["params"] if field["key"] == "source")
    values = {value for value, _label in source["options"]}
    assert {"auto", "web", "news", "arxiv", "the_hindu", "india", "academic",
            "developer", "custom"} <= values
    assert len(values) == len(source["options"])
    sort = next(field for field in meta["params"] if field["key"] == "sort")
    assert {value for value, _label in sort["options"]} == {
        "provider", "relevance", "newest"}


def test_web_search_requires_a_query_and_respects_permissions(tmp_path):
    assert missing_required_arguments("web.search", {}) == ["query"]
    with pytest.raises(ToolError, match="missing query"):
        execute_ability(
            {"id": "search", "type": "web.search", "config": {}}, {},
            {"agent": {"id": "test"}}, tmp_path,
        )
    policy = {"default": "allow", "tools": {
        "web.search": {"always_deny": [{"pattern": "secret"}]}}}
    assert check_permission("web.search", {"query": "secret budget"}, policy)[0] == DENY
    assert check_permission("web.search", {"query": "public budget"}, policy)[0] == "allow"


def test_model_input_cannot_widen_web_search_to_private_addresses(tmp_path):
    with pytest.raises(ToolError, match="Private addresses"):
        execute_ability(
            {"id": "search", "type": "web.search",
             "config": {"allow_private": False}},
            {"query": "budget", "url": "http://127.0.0.1:9/feed.xml",
             "source": "custom", "allow_private": True},
            {"agent": {"id": "test"}}, tmp_path,
        )


PROVIDER_PAYLOAD_CASES = [
    (
        "wikipedia",
        "en.wikipedia.org",
        {"query": {"search": [{
            "title": "Quantum mechanics", "pageid": 42,
            "snippet": '<span class="searchmatch">Branch</span> of physics',
            "timestamp": "2026-11-20T12:00:00Z"}]}},
        {"title": "Quantum mechanics", "url": "https://en.wikipedia.org/?curid=42",
         "source": "Wikipedia", "date": "2026-11-20", "snippet_has": "Branch of physics"},
    ),
    (
        "hackernews",
        "hn.algolia.com",
        {"hits": [{
            "objectID": "1", "title": "Show HN: Quantum",
            "url": "https://example.com/hn", "story_text": "A long story about qubits",
            "created_at": "2026-11-21T10:00:00.000Z"}]},
        {"title": "Show HN: Quantum", "url": "https://example.com/hn",
         "source": "Hacker News", "date": "2026-11-21", "snippet_has": "qubits"},
    ),
    (
        "reddit",
        "www.reddit.com",
        {"data": {"children": [{"data": {
            "title": "Quantum thread", "url": "https://example.com/reddit",
            "permalink": "/r/physics/comments/abc/", "subreddit": "physics",
            "selftext": "Thread summary", "created_utc": 1_700_000_000}}]}},
        {"title": "Quantum thread", "url": "https://example.com/reddit",
         "source": "r/physics", "date": "2023-11-14", "snippet_has": "Thread summary"},
    ),
    (
        "stackexchange",
        "api.stackexchange.com",
        {"items": [{
            "title": "How does quantum work?",
            "link": "https://stackoverflow.com/questions/1",
            "body": "<p>Explained</p>", "creation_date": 1_700_000_000}]},
        {"title": "How does quantum work?",
         "url": "https://stackoverflow.com/questions/1",
         "source": "Stack Overflow", "date": "2023-11-14", "snippet_has": "Explained"},
    ),
    (
        "github",
        "api.github.com/search/repositories",
        {"items": [{
            "full_name": "mariana/quantum", "html_url": "https://github.com/mariana/quantum",
            "description": "Quantum toolkit", "updated_at": "2026-11-20T08:00:00Z"}]},
        {"title": "mariana/quantum", "url": "https://github.com/mariana/quantum",
         "source": "GitHub", "date": "2026-11-20", "snippet_has": "Quantum toolkit"},
    ),
    (
        "github_issues",
        "api.github.com/search/issues",
        {"items": [{
            "title": "Quantum bug", "html_url": "https://github.com/mariana/quantum/issues/3",
            "body": "Repro steps",
            "repository_url": "https://api.github.com/repos/mariana/quantum",
            "updated_at": "2026-11-22T08:00:00Z"}]},
        {"title": "Quantum bug", "url": "https://github.com/mariana/quantum/issues/3",
         "source": "GitHub · quantum", "date": "2026-11-22", "snippet_has": "Repro steps"},
    ),
    (
        "crossref",
        "api.crossref.org",
        {"message": {"items": [{
            "title": ["Quantum methods"], "DOI": "10.1000/xyz",
            "abstract": "<jats:p>An abstract</jats:p>",
            "container-title": ["Journal of Tests"],
            "published": {"date-parts": [[2026, 11, 19]]}}]}},
        {"title": "Quantum methods", "url": "https://doi.org/10.1000/xyz",
         "source": "Journal of Tests", "date": "2026-11-19",
         "snippet_has": "An abstract"},
    ),
    (
        "openalex",
        "api.openalex.org",
        {"results": [{
            "display_name": "Quantum index", "doi": "https://doi.org/10.1000/open",
            "primary_location": {"source": {"display_name": "Open Journal"}},
            "publication_date": "2026-11-18",
            "abstract_inverted_index": {"Quantum": [0], "abstract": [1], "here": [2]}}]},
        {"title": "Quantum index", "url": "https://doi.org/10.1000/open",
         "source": "Open Journal", "date": "2026-11-18",
         "snippet_has": "Quantum abstract here"},
    ),
    (
        "pubmed",
        "eutils.ncbi.nlm.nih.gov",
        {"esearchresult": {"idlist": ["123456"]}},
        {"title": "PubMed 123456", "url": "https://pubmed.ncbi.nlm.nih.gov/123456/",
         "source": "PubMed"},
    ),
    (
        "semanticscholar",
        "api.semanticscholar.org",
        {"data": [{
            "title": "Quantum paper",
            "url": "https://www.semanticscholar.org/paper/1",
            "abstract": "Paper abstract", "venue": "NeurIPS"}]},
        {"title": "Quantum paper", "url": "https://www.semanticscholar.org/paper/1",
         "source": "NeurIPS", "snippet_has": "Paper abstract"},
    ),
    (
        "arxiv",
        "export.arxiv.org",
        ARXIV_ATOM,
        {"title": "Quantum preprints", "url": "https://arxiv.org/abs/2611.00001",
         "source": "arXiv", "date": "2026-11-20", "snippet_has": "preprint"},
    ),
]


@pytest.mark.parametrize("provider_id, host, body, expected", PROVIDER_PAYLOAD_CASES)
def test_provider_payloads_normalise_to_the_shared_result_shape(provider_id, host, body,
                                                                 expected):
    payload = body if isinstance(body, str) else json.dumps(body)
    fetch, calls = fetcher_for([(host, {"ok": True, "body": payload})])
    result = run_web_search(
        {"query": "quantum", "source": provider_id, "limit": 5}, fetch)
    assert result["providers_used"] == [provider_id]
    assert result["source_used"] == provider_id
    assert result["count"] >= 1
    first = result["results"][0]
    assert first["provider"] == provider_id
    assert first["kind"] == "web"
    for key in ("title", "url", "source", "date"):
        if key in expected:
            assert first[key] == expected[key]
    if expected.get("snippet_has"):
        assert expected["snippet_has"] in first["snippet"]
    assert calls and host in calls[0][0]


URL_BUILDER_CASES = [
    ("bing", {"region": "IN", "language": "en"}, "bing.com/search",
     {"q": "quantum computing", "format": "RSS", "setmkt": "en-IN", "setlang": "en"}),
    ("duckduckgo", {}, "api.duckduckgo.com",
     {"q": "quantum computing", "format": "json", "no_html": "1"}),
    ("mojeek", {}, "mojeek.com/search", {"q": "quantum computing", "fmt": "rss"}),
    ("wikipedia", {"language": "hi"}, "hi.wikipedia.org",
     {"srsearch": "quantum computing", "srlimit": "5", "list": "search"}),
    ("hackernews", {}, "hn.algolia.com",
     {"query": "quantum computing", "tags": "story", "hitsPerPage": "5"}),
    ("reddit", {}, "www.reddit.com",
     {"q": "quantum computing", "limit": "5", "sort": "relevance", "raw_json": "1"}),
    ("stackexchange", {}, "api.stackexchange.com",
     {"q": "quantum computing", "site": "stackoverflow", "pagesize": "5"}),
    ("github", {}, "api.github.com/search/repositories",
     {"q": "quantum computing", "per_page": "5", "sort": "stars"}),
    ("github_issues", {}, "api.github.com/search/issues",
     {"q": "quantum computing", "per_page": "5", "sort": "updated"}),
    ("arxiv", {}, "export.arxiv.org",
     {"search_query": "all:quantum computing", "max_results": "5"}),
    ("crossref", {}, "api.crossref.org",
     {"query": "quantum computing", "rows": "5"}),
    ("openalex", {}, "api.openalex.org",
     {"search": "quantum computing", "per-page": "5"}),
    ("pubmed", {}, "eutils.ncbi.nlm.nih.gov",
     {"term": "quantum computing", "retmax": "5", "db": "pubmed"}),
    ("semanticscholar", {}, "api.semanticscholar.org",
     {"query": "quantum computing", "limit": "5"}),
    ("yahoo_news", {}, "news.search.yahoo.com/rss",
     {"p": "quantum computing"}),
    ("hnrss", {}, "hnrss.org/newest", {"q": "quantum computing"}),
]


@pytest.mark.parametrize("source, extra, host, expected", URL_BUILDER_CASES)
def test_provider_url_builders_encode_query_options_and_limit(source, extra, host, expected):
    params = {"query": "quantum computing", "source": source, "limit": 5, **extra}
    result = run_web_search(params, lambda *_: None, dry_run=True)
    url = result["url"]
    assert host in url
    parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    for key, value in expected.items():
        assert parsed.get(key, [None])[0] == value


def test_static_feed_providers_and_top_feed_urls_without_a_query():
    registry = web_search.default_registry()
    static_urls = {
        "bbc": "https://feeds.bbci.co.uk/news/rss.xml",
        "bbc_hindi": "https://feeds.bbci.co.uk/hindi/rss.xml",
        "cnn": "https://rss.cnn.com/rss/edition.rss",
        "guardian_tech": "https://www.theguardian.com/technology/rss",
        "the_verge": "https://www.theverge.com/rss/index.xml",
        "the_hindu": "https://www.thehindu.com/news/feeder/default.rss",
        "times_of_india": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
        "economic_times": "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
        "nasa": "https://www.nasa.gov/feed/",
        "espn": "https://www.espn.com/espn/rss/news",
    }
    for provider_id, url in static_urls.items():
        provider = registry.provider(provider_id)
        assert provider is not None and provider.kind == "news"
        assert provider.build_url("quantum", {}) == url
        assert provider.query_filter is True
    assert registry.provider("yahoo_news").build_url("", {}) == "https://news.yahoo.com/rss/"
    assert registry.provider("hnrss").build_url("", {}) == "https://hnrss.org/frontpage"
    assert registry.provider("hnrss").query_filter is False


def test_feed_provider_filters_by_query_and_skips_when_nothing_matches():
    fetch, calls = fetcher_for([
        ("feeds.bbci.co.uk", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search({"query": "budget", "source": "bbc"}, fetch)
    assert result["providers_used"] == ["bbc"]
    assert result["count"] == 1
    assert result["results"][0]["title"] == "Budget passes after debate"
    assert result["results"][0]["provider"] == "bbc"
    assert result["results"][0]["kind"] == "news"
    assert len(calls) == 1 and "feeds.bbci.co.uk/news/rss.xml" in calls[0][0]

    with pytest.raises(WebSearchError, match="bbc: no items matched the query"):
        run_web_search({"query": "zebra", "source": "bbc"}, fetch)


def test_atom_feed_prefers_an_alternate_link_over_a_non_url_id():
    fetch, _ = fetcher_for([
        ("theverge.com/rss/index.xml", {"ok": True, "body": ATOM_WITH_URN_ID}),
    ])
    result = run_web_search({"query": "atom", "source": "the_verge"}, fetch)
    assert result["providers_used"] == ["the_verge"]
    first = result["results"][0]
    assert first["url"] == "https://example.com/atom-story"
    assert first["title"] == "Atom story"
    assert first["date"] == "2026-11-22"
    assert "Story summary" in first["snippet"]


def test_group_source_tries_members_in_order_and_falls_back():
    fetch, calls = fetcher_for([
        ("export.arxiv.org", {"ok": True, "body": "<html>not a feed</html>"}),
        ("api.crossref.org", {"ok": True, "body": json.dumps({
            "message": {"items": [{"title": ["Quantum methods"], "DOI": "10.1000/xyz"}]}
        })}),
    ])
    result = run_web_search(
        {"query": "quantum", "source": "academic", "scope": "web"}, fetch)
    assert result["providers_used"] == ["crossref"]
    assert result["providers_tried"] == ["arxiv", "crossref"]
    assert result["fallbacks"] and result["fallbacks"][0].startswith("arxiv:")
    assert result["results"][0]["url"] == "https://doi.org/10.1000/xyz"
    assert len(calls) == 2 and "export.arxiv.org" in calls[0][0]
    assert "api.crossref.org" in calls[1][0]


def test_group_source_mixes_web_and_news_and_scope_filters_the_family():
    def dry(params):
        return run_web_search(
            {"query": "quantum", **params}, lambda *_: None, dry_run=True)["providers"]

    assert dry({"source": "tech"}) == [
        "hackernews", "hnrss", "bbc_tech", "guardian_tech", "techcrunch",
        "the_verge", "wired", "ars_technica", "mit_tech_review"]
    assert dry({"source": "tech", "scope": "web"}) == ["hackernews"]
    assert dry({"source": "tech", "scope": "news"}) == [
        "hnrss", "bbc_tech", "guardian_tech", "techcrunch", "the_verge",
        "wired", "ars_technica", "mit_tech_review"]
    assert dry({"source": "india"}) == [
        "bbc_hindi", "the_hindu", "times_of_india", "indian_express", "ndtv",
        "hindustan_times", "livemint", "economic_times", "firstpost"]
    with pytest.raises(WebSearchError, match="No news providers are registered for search group 'academic'"):
        dry({"source": "academic", "scope": "news"})


def test_comma_separated_sources_fall_back_in_order_and_merge_families():
    def dry(source):
        return run_web_search(
            {"query": "quantum", "source": source}, lambda *_: None, dry_run=True)

    planned = dry("wikipedia, arxiv, the_hindu")
    assert planned["providers"] == ["wikipedia", "arxiv", "the_hindu"]
    assert "wikipedia.org" in planned["urls_tried"][0]
    assert "export.arxiv.org" in planned["urls_tried"][1]
    assert "thehindu.com" in planned["urls_tried"][2]

    wiki = json.dumps({"query": {"search": [{
        "title": "Budget methods", "pageid": 7, "snippet": "Budget overview"}]}})
    fetch, calls = fetcher_for([
        ("wikipedia.org", {"ok": True, "body": wiki}),
        ("thehindu.com", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    result = run_web_search(
        {"query": "budget", "source": "wikipedia, arxiv, the_hindu"}, fetch)
    assert result["providers_used"] == ["wikipedia", "the_hindu"]
    assert result["providers_tried"] == ["wikipedia", "the_hindu"]
    assert result["count"] == 2
    assert [item["provider"] for item in result["results"]] == ["wikipedia", "the_hindu"]
    assert len(calls) == 2  # arxiv is skipped after wikipedia succeeds

    fetch, _ = fetcher_for([
        ("wikipedia.org", {"ok": True, "body": "not json"}),
        ("hn.algolia.com", {"ok": True, "body": json.dumps({"hits": [{
            "objectID": "9", "title": "Hacker story", "url": "https://example.com/hn"}]})}),
    ])
    result = run_web_search({"query": "quantum", "source": "wikipedia, hackernews"}, fetch)
    assert result["providers_used"] == ["hackernews"]
    assert result["providers_tried"] == ["wikipedia", "hackernews"]
    assert result["fallbacks"] == ["wikipedia: not valid Wikipedia JSON"]


def test_source_aliases_normalise_and_unknown_sources_are_actionable():
    def planned(source):
        return run_web_search(
            {"query": "quantum", "source": source}, lambda *_: None, dry_run=True)["providers"]

    assert planned("Stack Overflow") == ["stackexchange"]
    assert planned("Hacker News") == ["hackernews"]
    assert planned("Google News") == ["google_news"]
    assert planned("the hindu") == ["the_hindu"]
    assert planned("hindu") == ["the_hindu"]
    assert planned("open_alex") == ["openalex"]
    assert planned("wikipedia, wiki") == ["wikipedia"]

    with pytest.raises(WebSearchError, match="Unknown search source 'nonsense'") as error:
        planned("nonsense")
    assert "provider id" in str(error.value) and "group" in str(error.value)
    with pytest.raises(WebSearchError, match="comma-separated source list"):
        planned("auto, bing")
    with pytest.raises(WebSearchError, match="source=custom needs a feed url"):
        run_web_search({"query": "quantum", "source": "custom"}, lambda *_: None, dry_run=True)


def test_malformed_provider_payload_names_the_provider():
    fetch, _ = fetcher_for([
        ("hn.algolia.com", {"ok": True, "body": "not json"}),
    ])
    with pytest.raises(WebSearchError, match="hackernews: not valid Hacker News JSON"):
        run_web_search({"query": "quantum", "source": "hackernews"}, fetch)

    fetch, _ = fetcher_for([
        ("api.crossref.org", {"ok": True, "body": json.dumps({"message": "wrong shape"})}),
    ])
    with pytest.raises(WebSearchError, match="No web search results"):
        run_web_search({"query": "quantum", "source": "crossref"}, fetch)


def test_html_to_text_handles_skipped_raw_text_and_malformed_markup():
    cases = {
        "<p>Hello <b>world</b></p><script>if (a < b) x();</script>": "Hello world",
        "<style>p{color:red}</style><div>visible &amp; text</div>": "visible & text",
        "<head><title>Hidden</title></head><body>Shown</body>": "Shown",
        "<svg><path d='x'/></svg><p>After</p>": "After",
        "<xmp><b>literal</b></xmp>": "<b>literal</b>",
        "<textarea>a &amp; b</textarea>": "a & b",
        "<iframe><b>ignored</b></iframe>Visible": "Visible",
        "<!-- comment --><p>Text</p>": "Text",
        "a < b > c and <3 stay text": "a < b > c and <3 stay text",
        "<p>block</p><p>lines</p>": "block\nlines",
    }
    for document, expected in cases.items():
        assert web_search.html_to_text(document) == expected, document


def test_domain_filters_include_exclude_and_drive_provider_fallback():
    fetch, _ = fetcher_for([
        ("bing.com/search", {"ok": True, "body": WEB_RSS.decode("utf-8")}),
    ])
    included = run_web_search(
        {"query": "story", "source": "bing",
         "domains": "https://www.example.org/path"}, fetch)
    assert included["domains"] == ["example.org"]
    assert [item["url"] for item in included["results"]] == [
        "https://example.org/other"]

    excluded = run_web_search(
        {"query": "story", "source": "bing", "exclude_domains": "www.example.com"},
        fetch)
    assert [item["url"] for item in excluded["results"]] == [
        "https://example.org/other"]

    fetch, calls = fetcher_for([
        ("bing.com/search", {"ok": True, "body": WEB_RSS.decode("utf-8")}),
        ("api.duckduckgo.com", {"ok": True, "body": DDG_JSON}),
        ("mojeek.com/search", {"ok": True, "body": OTHER_RSS.decode("utf-8")}),
    ])
    result = run_web_search(
        {"query": "story", "scope": "web", "domains": "news.example.net"}, fetch)
    assert result["providers_used"] == ["mojeek"]
    assert [item["url"] for item in result["results"]] == [
        "https://news.example.net/item"]
    assert "bing: no results matched the domain filter" in result["fallbacks"]
    assert "duckduckgo: no results matched the domain filter" in result["fallbacks"]
    assert len(calls) == 3

    with pytest.raises(WebSearchError, match="Invalid domain filter"):
        run_web_search({"query": "story", "domains": "bad domain!"},
                       lambda *_: None, dry_run=True)


def test_domain_filters_add_operators_only_for_engines_that_support_them():
    engine = run_web_search({
        "query": "quantum computing", "source": "bing",
        "domains": "arxiv.org, nature.com", "exclude_domains": "spam.example",
    }, lambda *_: None, dry_run=True)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(engine["url"]).query)["q"][0]
    assert query == (
        "quantum computing site:arxiv.org site:nature.com -site:spam.example")

    encyclopedia = run_web_search({
        "query": "quantum computing", "source": "wikipedia", "domains": "arxiv.org",
    }, lambda *_: None, dry_run=True)
    search = urllib.parse.parse_qs(
        urllib.parse.urlsplit(encyclopedia["url"]).query)["srsearch"][0]
    assert search == "quantum computing"


def test_date_range_filters_validate_and_report_mismatches():
    fetch, _ = fetcher_for([
        ("news.google.com", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    since = run_web_search(
        {"query": "budget", "scope": "news", "since": "2026-11-21"}, fetch)
    assert since["requested_since"] == "2026-11-21"
    assert since["date_range_matched"] is True
    assert since["count"] == 1
    assert since["results"][0]["title"] == "Rain expected in the north"

    until = run_web_search(
        {"query": "budget", "scope": "news", "until": "2026-11-20"}, fetch)
    assert until["count"] == 1
    assert until["results"][0]["title"] == "Budget passes after debate"

    missed = run_web_search(
        {"query": "budget", "scope": "news", "since": "2026-12-01"}, fetch)
    assert missed["date_range_matched"] is False
    assert missed["count"] == 2
    assert "No items matched the date range since 2026-12-01" in missed["note"]
    assert "2026-11-21" in missed["note"]

    for params, message in [
        ({"query": "budget", "since": "not-a-date"}, "since must be a date"),
        ({"query": "budget", "since": "2026-11-21", "until": "2026-11-20"},
         "since must be on or before until"),
        ({"query": "budget", "recency": "soon"}, "recency must be a duration"),
        ({"query": "budget", "sort": "random"}, "sort must be provider"),
    ]:
        with pytest.raises(WebSearchError, match=message):
            run_web_search(params, lambda *_: None, dry_run=True)


def test_recency_filters_relative_to_today():
    now = datetime.now(timezone.utc)
    recent = format_datetime(now - timedelta(days=1))
    old = format_datetime(now - timedelta(days=40))
    feed = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel><title>Recency feed</title>'
        f'<item><title>Budget recent</title><link>https://example.com/recent</link>'
        f'<pubDate>{recent}</pubDate></item>'
        f'<item><title>Budget old</title><link>https://example.com/old</link>'
        f'<pubDate>{old}</pubDate></item></channel></rss>')
    fetch, _ = fetcher_for([
        ("news.google.com", {"ok": True, "body": feed}),
    ])
    result = run_web_search(
        {"query": "budget", "scope": "news", "recency": "7d"}, fetch)
    assert result["recency"] == "7d"
    cutoff = date.fromisoformat(result["requested_since"])
    expected = (now - timedelta(days=7)).date()
    assert cutoff in {expected - timedelta(days=1), expected,
                      expected + timedelta(days=1)}
    assert result["date_range_matched"] is True
    assert [item["url"] for item in result["results"]] == ["https://example.com/recent"]


def test_ranking_pagination_facets_and_per_domain_cap():
    hits = [
        {"objectID": "1", "title": "Quantum computing overview",
         "url": "https://a.example.com/one", "story_text": "quantum computing",
         "created_at": "2026-11-21T00:00:00Z"},
        {"objectID": "2", "title": "Quantum guide",
         "url": "https://a.example.com/two", "story_text": "computing notes",
         "created_at": "2026-11-20T00:00:00Z"},
        {"objectID": "3", "title": "Computing news",
         "url": "https://b.example.org/three", "story_text": "quantum mentions",
         "created_at": "2026-11-22T00:00:00Z"},
        {"objectID": "4", "title": "Other story",
         "url": "https://c.example.net/four", "story_text": "nothing",
         "created_at": "2026-11-19T00:00:00Z"},
    ]
    hn_fetch, _ = fetcher_for([
        ("hn.algolia.com", {"ok": True, "body": json.dumps({"hits": hits})}),
    ])
    result = run_web_search({
        "query": "quantum computing", "source": "hackernews",
        "sort": "relevance", "offset": 1, "limit": 2,
    }, hn_fetch)
    assert result["total"] == 4 and result["count"] == 2
    assert result["truncated"] is True and result["offset"] == 1
    assert result["sort"] == "relevance"
    assert [item["title"] for item in result["results"]] == [
        "Quantum guide", "Computing news"]
    assert [item["rank"] for item in result["results"]] == [2, 3]
    assert [item["ref"] for item in result["results"]] == ["r2", "r3"]
    assert result["results"][0]["score"] == 4.0
    assert result["results"][1]["score"] == 4.0
    assert result["facets"]["kinds"] == {"web": 4}
    assert result["facets"]["domains"] == {
        "a.example.com": 2, "b.example.org": 1, "c.example.net": 1}

    capped = run_web_search({
        "query": "quantum computing", "source": "hackernews", "max_per_domain": 1,
    }, hn_fetch)
    assert capped["total"] == 3 and capped["max_per_domain"] == 1
    assert [item["url"] for item in capped["results"]] == [
        "https://a.example.com/one", "https://b.example.org/three",
        "https://c.example.net/four"]
    assert capped["results"][0]["score"] == 8.0

    news_fetch, _ = fetcher_for([
        ("news.google.com", {"ok": True, "body": NEWS_RSS.decode("utf-8")}),
    ])
    newest = run_web_search(
        {"query": "budget", "scope": "news", "sort": "newest"}, news_fetch)
    assert [item["title"] for item in newest["results"]] == [
        "Rain expected in the north", "Budget passes after debate"]
    default = run_web_search({"query": "budget", "scope": "news"}, news_fetch)
    assert [item["title"] for item in default["results"]] == [
        "Budget passes after debate", "Rain expected in the north"]


def test_fetch_pages_reads_top_results_and_reports_failures():
    hits = [
        {"objectID": "1", "title": "Quantum page",
         "url": "https://pages.example/html", "story_text": "quantum"},
        {"objectID": "2", "title": "Quantum broken",
         "url": "https://pages.example/fail", "story_text": "quantum"},
        {"objectID": "3", "title": "Quantum binary",
         "url": "https://pages.example/bin", "story_text": "quantum"},
        {"objectID": "4", "title": "Quantum plain",
         "url": "https://pages.example/plain", "story_text": "quantum"},
    ]
    fetch, calls = fetcher_for([
        ("hn.algolia.com", {"ok": True, "body": json.dumps({"hits": hits})}),
        ("pages.example/html", {
            "ok": True, "headers": {"Content-Type": "text/html; charset=utf-8"},
            "body": ("<html><body><h1>Quantum</h1><script>evil()</script>"
                     "<p>Readable quantum text &amp; more.</p></body></html>")}),
        ("pages.example/fail", {"ok": False, "status": 500, "error": "HTTP 500"}),
        ("pages.example/bin", {
            "ok": True, "headers": {"Content-Type": "application/pdf"},
            "body": "%PDF-1.4"}),
        ("pages.example/plain", {
            "ok": True, "headers": {"Content-Type": "text/plain"},
            "body": "Plain quantum content"}),
    ])
    result = run_web_search({
        "query": "quantum", "source": "hackernews", "fetch_pages": 2,
        "max_page_chars": 1000,
    }, fetch)
    first = result["results"][0]
    assert "Readable quantum text & more." in first["content"]
    assert "evil()" not in first["content"]
    assert first["content_chars"] == len(first["content"])
    assert first["content_truncated"] is False
    assert result["pages_requested"] == 2 and result["pages_fetched"] == 1
    assert result["results"][1]["content_error"] == "HTTP 500"
    assert result["page_failures"] == ["https://pages.example/fail: HTTP 500"]
    assert "page_failures" in result["note"]
    assert len(calls) == 3
    assert all(timeout == 15.0 and allow_private is False
               for _, timeout, allow_private in calls)

    long_html = "<!DOCTYPE html><html><body><p>" + "quantum " * 80 + "</p></body></html>"
    fetch, _ = fetcher_for([
        ("hn.algolia.com", {"ok": True, "body": json.dumps({"hits": hits})}),
        ("pages.example/html", {"ok": True, "body": long_html}),
        ("pages.example/fail", {"ok": True, "body": "ok"}),
        ("pages.example/bin", {
            "ok": True, "headers": {"Content-Type": "application/pdf"},
            "body": "%PDF-1.4"}),
        ("pages.example/plain", {
            "ok": True, "headers": {"Content-Type": "text/plain"},
            "body": "Plain quantum content"}),
    ])
    bounded = run_web_search({
        "query": "quantum", "source": "hackernews", "fetch_pages": 4,
        "max_page_chars": 200,
    }, fetch)
    html_item, ok_item, bin_item, plain_item = bounded["results"]
    assert html_item["content_truncated"] is True
    assert html_item["content"].endswith("…") and len(html_item["content"]) <= 201
    assert html_item["content_type"] == "text/html"
    assert ok_item["content"] == "ok"
    assert bin_item["content_error"] == "unsupported content type application/pdf"
    assert plain_item["content"] == "Plain quantum content"
    assert plain_item["content_truncated"] is False
    assert bounded["pages_fetched"] == 3 and len(bounded["page_failures"]) == 1


def test_web_search_new_options_normalise_and_validate():
    normalised = normalise_tool_arguments("web.search", {
        "q": "quantum", "site": "example.org, arxiv.org",
        "exclude_sites": "spam.example", "after": "2026-11-01",
        "before": "2026-11-30", "freshness": "7d", "skip": "2",
        "order_by": "relevance", "per_domain": "2", "pages": "3",
        "page_chars": "1200",
    })
    assert normalised["domains"] == "example.org, arxiv.org"
    assert normalised["exclude_domains"] == "spam.example"
    assert normalised["since"] == "2026-11-01"
    assert normalised["until"] == "2026-11-30"
    assert normalised["recency"] == "7d"
    assert normalised["offset"] == 2 and normalised["max_per_domain"] == 2
    assert normalised["sort"] == "relevance"
    assert normalised["fetch_pages"] == 3
    assert normalised["max_page_chars"] == 1200

    listed = normalise_tool_arguments("web.search", {
        "query": "quantum", "domains": '[\"example.org\", \"arxiv.org\"]',
    })
    assert listed["domains"] == ["example.org", "arxiv.org"]
    result = run_web_search(
        {"query": "quantum", **listed}, lambda *_: None, dry_run=True)
    assert result["domains"] == ["example.org", "arxiv.org"]


def test_web_search_ability_fetches_result_pages_through_the_guarded_fetcher(tmp_path):
    base = {"url": ""}

    def feed(handler, payload):
        body = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<rss version="2.0"><channel><title>Local feed</title>'
            f'<item><title>Budget story</title><link>{base["url"]}/page</link>'
            '<description>budget details</description></item>'
            '</channel></rss>')
        return 200, body.encode("utf-8"), {
            "Content-Type": "application/rss+xml"}

    def page(handler, payload):
        return 200, ("<html><body><h1>Budget</h1>"
                     "<p>Page budget body.</p></body></html>").encode("utf-8"), {
            "Content-Type": "text/html"}

    provider = mock_provider({
        ("GET", "/feed.xml"): feed,
        ("GET", "/page"): page,
    })
    with serving(provider) as url:
        base["url"] = url
        result = execute_ability(
            {"id": "search", "type": "web.search",
             "config": {"allow_private": True, "fetch_pages": 1,
                        "max_page_chars": 500}},
            {"query": "budget", "url": url + "/feed.xml", "source": "custom"},
            {"agent": {"id": "test"}}, tmp_path,
        )
    assert result["pages_fetched"] == 1
    assert result["pages_requested"] == 1
    assert "Page budget body." in result["results"][0]["content"]
    assert result["results"][0]["content_type"] == "text/html"
