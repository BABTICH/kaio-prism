from __future__ import annotations

import asyncio

from fakes import build_service


def test_service_answers_with_citations_and_ranked_sources(tmp_path) -> None:
    service, store = asyncio.run(build_service(tmp_path))

    response = asyncio.run(service.search("ventricule gauche paroi epaisse"))

    assert not response.abstained
    assert response.answer is not None and "[c1]" in response.answer
    assert response.gate == "rerank"
    assert response.sources
    assert response.sources[0].citation_id == "c1"
    assert response.sources[0].document_title == "Cardiologie"
    assert response.sources[0].section_path == "Cardiologie"
    assert "paroi epaisse" in response.sources[0].snippet
    assert response.latency_ms >= 0

    traces = asyncio.run(store.list_traces())
    assert len(traces) == 1
    assert traces[0].outcome == "answered"
    assert traces[0].gate == "rerank"
    assert traces[0].cited_chunk_ids


def test_service_abstains_on_low_relevance_and_writes_one_trace(tmp_path) -> None:
    service, store = asyncio.run(build_service(tmp_path, relevance=1.0))

    response = asyncio.run(service.search("ventricule gauche paroi epaisse"))

    assert response.abstained
    assert response.answer is None
    assert response.sources == []
    assert response.gate == "below_threshold"

    traces = asyncio.run(store.list_traces())
    assert len(traces) == 1
    assert traces[0].outcome == "refused"
    assert traces[0].gate == "below_threshold"


def test_service_empty_query_is_a_bad_request(tmp_path) -> None:
    from prism.errors import BadRequestError

    service, _store = asyncio.run(build_service(tmp_path))
    try:
        asyncio.run(service.search("   "))
    except BadRequestError as exc:
        assert "empty" in exc.message
    else:  # pragma: no cover
        raise AssertionError("an empty query must raise BadRequestError")


def test_service_limit_is_clamped(tmp_path) -> None:
    service, _store = asyncio.run(build_service(tmp_path))
    response = asyncio.run(service.search("ventricule gauche", limit=999))
    assert not response.abstained
    assert len(response.sources) <= 20
