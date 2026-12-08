"""Mocked unit tests for Wikipedia and OpenAlex scientific research clients."""

from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.research import (  # noqa: E402
    OpenAlexClient,
    ResearchClientError,
    ResearchSource,
    WikipediaClient,
    reconstruct_abstract,
    sanitize_untrusted_text,
)


class _FakeResponse:
    def __init__(self, payload: str) -> None:
        self._data = payload.encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestResearchClients(unittest.TestCase):
    def test_sanitize_untrusted_text_and_model_serialization(self) -> None:
        cleaned = sanitize_untrusted_text(
            "<script>alert(1)</script>Earth\x00\x07 orbits   the Sun.", max_length=200
        )
        self.assertNotIn("<script>", cleaned)
        self.assertNotIn("\x00", cleaned)
        self.assertIn("Earth", cleaned)

        src = ResearchSource(
            source_id="wikipedia:123",
            title="Earth",
            url="https://en.wikipedia.org/wiki/Earth",
            publisher="Wikipedia",
            excerpt="Earth is the third planet.",
            publication_date="2026-01-01",
            retrieved_at="2026-12-08T00:00:00+00:00",
            source_type="wikipedia",
            content_kind="excerpt",
        )
        self.assertEqual(src.to_dict()["source_type"], "wikipedia")
        self.assertEqual(src.to_dict()["content_kind"], "excerpt")

    def test_wikipedia_client_retrieves_summary_with_user_agent_and_retries_429(self) -> None:
        seen_headers: list[dict[str, str]] = []
        opener = MagicMock()
        opener.open.side_effect = [
            urllib.error.HTTPError(
                "https://en.wikipedia.org/w/api.php",
                429,
                "Too Many Requests",
                {"Retry-After": "1"},
                io.BytesIO(b""),
            ),
            _FakeResponse(
                json.dumps(
                    {
                        "query": {
                            "search": [
                                {
                                    "title": "Neutron star",
                                    "pageid": 42,
                                    "timestamp": "2026-10-01T00:00:00Z",
                                }
                            ]
                        }
                    }
                )
            ),
            _FakeResponse(
                json.dumps(
                    {
                        "title": "Neutron star",
                        "pageid": 42,
                        "extract": "A neutron star is the collapsed core of a massive supergiant star.",
                        "content_urls": {
                            "desktop": {"page": "https://en.wikipedia.org/wiki/Neutron_star"}
                        },
                    }
                )
            ),
            _FakeResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "42": {
                                    "pageid": 42,
                                    "title": "Neutron star",
                                    "extract": "",
                                }
                            }
                        }
                    }
                )
            ),
        ]

        def _capture_open(req, timeout=10.0):
            seen_headers.append(dict(req.header_items()))
            return opener.open.side_effect.pop(0) if False else None

        sleeps: list[float] = []
        client = WikipediaClient(
            max_retries=2,
            sleep_fn=sleeps.append,
            opener=opener,
        )
        results = client.search("neutron star", limit=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source_id, "wikipedia:42")
        self.assertEqual(results[0].publisher, "Wikipedia")
        self.assertEqual(results[0].content_kind, "excerpt")
        self.assertIn("collapsed core", results[0].excerpt)
        self.assertEqual(sleeps, [1.0])
        first_req = opener.open.call_args_list[0].args[0]
        self.assertIn("ScienceShorts-AI", first_req.get_header("User-agent"))

    def test_wikipedia_client_handles_empty_malformed_and_unavailable(self) -> None:
        opener = MagicMock()
        opener.open.return_value = _FakeResponse("{not valid json")
        client = WikipediaClient(opener=opener, sleep_fn=lambda _d: None)
        self.assertEqual(client.search("black hole"), [])
        with self.assertRaises(ResearchClientError):
            client.search("black hole", raise_on_error=True)

    def test_openalex_reconstruct_abstract_and_distinguishes_metadata_only(self) -> None:
        self.assertEqual(
            reconstruct_abstract({"Neutron": [0], "stars": [1], "spin": [2], "fast.": [3]}),
            "Neutron stars spin fast.",
        )
        self.assertEqual(reconstruct_abstract(None), "")

        opener = MagicMock()
        opener.open.return_value = _FakeResponse(
            json.dumps(
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "title": "Magnetar Spin-Down",
                            "doi": "https://doi.org/10.1000/test1",
                            "publication_date": "2024-05-01",
                            "primary_location": {
                                "landing_page_url": "https://example.org/w1",
                                "source": {"display_name": "Astrophysical Journal"},
                            },
                            "authorships": [{"author": {"display_name": "A. Researcher"}}],
                            "abstract_inverted_index": {"Magnetars": [0], "emit": [1], "X-rays.": [2]},
                            "cited_by_count": 15,
                        },
                        {
                            "id": "https://openalex.org/W2",
                            "title": "Metadata Only Work",
                            "publication_date": "2023-01-01",
                            "primary_location": {},
                            "authorships": [],
                            "abstract_inverted_index": None,
                            "cited_by_count": 2,
                        },
                    ]
                }
            )
        )
        client = OpenAlexClient(
            api_key="test-key",
            opener=opener,
            sleep_fn=lambda _d: None,
        )
        sources = client.search("magnetar", limit=2)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0].content_kind, "abstract")
        self.assertEqual(sources[0].excerpt, "Magnetars emit X-rays.")
        self.assertEqual(sources[0].publisher, "Astrophysical Journal")
        self.assertEqual(sources[0].authors, ("A. Researcher",))
        self.assertEqual(sources[1].content_kind, "metadata_only")
        self.assertEqual(sources[1].excerpt, "")

        req = opener.open.call_args_list[0].args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")

    def test_openalex_handles_unavailable_and_429(self) -> None:
        opener = MagicMock()
        opener.open.side_effect = urllib.error.URLError("network down")
        client = OpenAlexClient(opener=opener, max_retries=1, sleep_fn=lambda _d: None)
        self.assertEqual(client.search("quasar"), [])
        with self.assertRaises(ResearchClientError):
            client.search("quasar", raise_on_error=True)

    def test_wikipedia_selects_relevant_article_sections(self) -> None:
        opener = MagicMock()
        opener.open.side_effect = [
            _FakeResponse(
                json.dumps({"query": {"search": [{"title": "Magnetosphere", "pageid": 77}]}})
            ),
            _FakeResponse(
                json.dumps(
                    {
                        "title": "Magnetosphere",
                        "pageid": 77,
                        "extract": "Lead intro.",
                        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Magnetosphere"}},
                    }
                )
            ),
            _FakeResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "77": {
                                    "extract": (
                                        "Lead intro.\n\n"
                                        "== History ==\nEarly compass observations.\n\n"
                                        "== Solar wind interaction ==\nThe magnetosphere deflects charged solar wind particles.\n\n"
                                        "== See also ==\nOther links."
                                    )
                                }
                            }
                        }
                    }
                )
            ),
        ]
        client = WikipediaClient(opener=opener, sleep_fn=lambda _d: None)
        res = client.search("solar wind magnetosphere", limit=1)
        self.assertEqual(len(res), 1)
        self.assertIn("Solar wind interaction", res[0].excerpt)
        self.assertIn("deflects charged solar wind particles", res[0].excerpt)
        self.assertNotIn("See also", res[0].excerpt)


if __name__ == "__main__":
    unittest.main()
