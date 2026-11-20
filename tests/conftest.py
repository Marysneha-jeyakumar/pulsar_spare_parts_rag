"""Shared fixtures. DB tests are skipped (not failed) if PostgreSQL is unreachable.

No test makes a paid API call: LLM behaviour is tested with fake clients.

Two worlds:
  * default tests run against the VERIFIED assembly 28 only (16 records), exactly as before the
    full catalogue was imported: retrieval is scoped with HybridRetriever(assembly_scope=(28,)).
  * tests marked @pytest.mark.full_catalogue run against all 48 assemblies.
"""
from __future__ import annotations

import pytest

from app import retrieval
from app.db import DatabaseUnavailableError, connect
from app.llm_client import TemplateAnswerer
from app.rag import RagPipeline
from app.retrieval import HybridRetriever

VERIFIED_SCOPE = (28,)


def pytest_configure(config):
    config.addinivalue_line("markers", "full_catalogue: run against the whole 88-page catalogue, not assembly 28")


@pytest.fixture(autouse=True)
def default_scope(request):
    """Anything created inside a test without an explicit scope sees the verified assembly only,
    unless the test is marked full_catalogue."""
    old = retrieval.DEFAULT_SCOPE
    retrieval.DEFAULT_SCOPE = None if request.node.get_closest_marker("full_catalogue") else VERIFIED_SCOPE
    yield
    retrieval.DEFAULT_SCOPE = old


@pytest.fixture(scope="session")
def conn():
    try:
        connection = connect()
    except DatabaseUnavailableError as exc:
        pytest.skip(f"database not available: {exc}")
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def retriever(conn):
    return HybridRetriever(conn, assembly_scope=VERIFIED_SCOPE)


@pytest.fixture(scope="session")
def profile(retriever):
    return retriever.catalogue_profile()


@pytest.fixture(scope="session")
def pipeline(conn, retriever):
    return RagPipeline(conn, generator=TemplateAnswerer(), retriever=retriever)


@pytest.fixture(scope="session")
def full_retriever(conn):
    return HybridRetriever(conn, assembly_scope=None)


@pytest.fixture(scope="session")
def full_profile(full_retriever):
    return full_retriever.catalogue_profile()


@pytest.fixture(scope="session")
def full_pipeline(conn, full_retriever):
    return RagPipeline(conn, generator=TemplateAnswerer(), retriever=full_retriever)
