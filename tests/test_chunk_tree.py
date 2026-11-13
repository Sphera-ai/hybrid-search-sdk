from __future__ import annotations

import logging
from math import ceil
from random import randint

import pytest

from hybridsearch import (
    ChunkMod,
    Document,
    DocumentInformations,
    EmbeddingModel,
    HybridSearch,
    Preprocessing,
)
from hybridsearch.exceptions import InvalidRequest, ServerError
from hybridsearch.models import Filter, Operator
from tests.demo_docs import DEMO_DOCS, setup_document

"""
Integration tests for the two-level chunk tree: they need the dev stack
running (see hybrid-search/docker-compose.dev.yaml) and exercise the
enriched /create-document response, the 409 on re-import, the tree filters
and the default exclusion of section parents.
"""

logger = logging.getLogger(__name__)

_PDF_URL = "https://css4.pub/2015/textbook/somatosensory.pdf"
_TREE_FILE_ID = "tree_doc_e2e"
_QUERY = "sensory information in receptors"

# a document-supporting schema without the chunk tree fields, mimicking a
# collection created before the feature
LEGACY_SCHEMA = {
    "fields": [
        {"name": "text", "type": "string"},
        {
            "name": "embedding",
            "type": "float[]",
            "embed": {
                "from": ["text"],
                "model_config": {
                    "model_name": EmbeddingModel.MULTILINGUAL_E5_SMALL.value
                },
            },
        },
        {"name": "start_page", "type": "int32"},
        {"name": "end_page", "type": "int32"},
        {"name": "start_sentence", "type": "int32"},
        {"name": "end_sentence", "type": "int32"},
        {"name": "file_id", "type": "string", "facet": True},
    ],
    "metadata": {"embedding_model": EmbeddingModel.MULTILINGUAL_E5_SMALL.value},
}


def _tree_document(file_id: str = _TREE_FILE_ID) -> Document:
    return Document(
        preprocessing=Preprocessing(
            build_tree=True, section_window=2, chunk_mode=ChunkMod.SEMANTIC
        ),
        default_fields=DocumentInformations(file_id=file_id),
        file=_PDF_URL,
        fields={},
    )


@pytest.fixture(scope="module")
def tree_collection(hs: HybridSearch):
    """A tree-ready collection holding one document ingested with
    build_tree=True; yields (name, enriched create-document response)."""
    name = f"test_collection_{randint(1000000, 100000000)}"
    hs.create_collection(name)
    response = hs.create_document(name, _tree_document())
    yield name, response
    try:
        hs.delete_collection(name)
    except Exception:
        logger.warning("Could not clean up collection %s", name)


@pytest.fixture(scope="module")
def legacy_collection(hs: HybridSearch):
    """A pre-tree-feature collection (no chunk tree fields) holding one
    document ingested the legacy way."""
    name = f"test_collection_{randint(1000000, 100000000)}"
    hs.create_custom_collection(name, schema=LEGACY_SCHEMA)
    hs.create_document(name, setup_document("legacy_doc", _PDF_URL))
    yield name
    try:
        hs.delete_collection(name)
    except Exception:
        logger.warning("Could not clean up collection %s", name)


def test_enriched_response(hs: HybridSearch, tree_collection):
    """build_tree=True answers with the tree metadata: deterministic ids,
    ancestors, coherent offsets and one parent per window-sized group."""
    _, response = tree_collection
    assert isinstance(response, dict)
    assert response["ok"] is True

    chunks = response["chunks"]
    sections = response["sections"]
    assert len(chunks) >= 2
    assert len(sections) == ceil(len(chunks) / 2)

    assert [c["chunk_id"] for c in chunks] == [
        f"{_TREE_FILE_ID}_c{i}" for i in range(len(chunks))
    ]
    assert [s["chunk_id"] for s in sections] == [
        f"{_TREE_FILE_ID}_p{g}" for g in range(len(sections))
    ]

    for entry in chunks:
        assert entry["chunk_level"] == 0
        if entry["parent_chunk_id"] is None:
            assert entry["ancestors"] == []
        else:
            assert entry["ancestors"] == [entry["parent_chunk_id"]]

    for section in sections:
        assert section["chunk_level"] == 1
        assert section["parent_chunk_id"] is None
        assert section["ancestors"] == []
        children = [c for c in chunks if c["parent_chunk_id"] == section["chunk_id"]]
        # groups are contiguous, of window size (2), last one possibly partial
        assert 1 <= len(children) <= 2
        assert section["start_page"] == min(c["start_page"] for c in children)
        assert section["end_page"] == max(c["end_page"] for c in children)
        assert section["start_sentence"] == min(c["start_sentence"] for c in children)
        assert section["end_sentence"] == max(c["end_sentence"] for c in children)

    # every chunk without a parent can only be the single leftover of the
    # last partial group
    orphans = [c for c in chunks if c["parent_chunk_id"] is None]
    assert len(orphans) <= 1


def test_rerun_same_document_conflicts(hs: HybridSearch, tree_collection):
    """Re-importing a file whose deterministic ids already exist answers 409."""
    name, _ = tree_collection
    with pytest.raises(ServerError) as excinfo:
        hs.create_document(name, _tree_document())
    assert excinfo.value.status_code == 409


def test_default_excludes_sections(hs: HybridSearch, tree_collection):
    """By default the section parents never show up in search results."""
    name, _ = tree_collection
    for results in (
        hs.hybrid_search(
            collection_name=name, query=_QUERY, num_results=5, ft_search_field="text"
        ),
        hs.semantic_search(collection_name=name, query=_QUERY, num_results=5),
    ):
        assert results
        for result in results:
            assert result["document"].get("chunk_level") != 1
            assert result["document"]["id"].startswith(f"{_TREE_FILE_ID}_c")


def test_sections_are_searchable(hs: HybridSearch, tree_collection):
    """Parents are real documents: an explicit chunk_level filter returns
    them (the service does not inject chunk_level:=0 when the caller already
    filters on chunk_level)."""
    name, response = tree_collection
    results = hs.hybrid_search(
        collection_name=name,
        query=_QUERY,
        num_results=5,
        ft_search_field="text",
        filters=[Filter(field="chunk_level", operator=Operator.EQUAL, value=1)],
        include_sections=True,
    )
    assert results
    section_ids = {s["chunk_id"] for s in response["sections"]}
    for result in results:
        assert result["document"].get("chunk_level") == 1
        assert result["document"]["id"] in section_ids


def test_tree_filters(hs: HybridSearch, tree_collection):
    """MATCH on parent_chunk_id and IN on ancestors retrieve the children."""
    name, response = tree_collection
    first_parent = response["sections"][0]["chunk_id"]

    results = hs.hybrid_search(
        collection_name=name,
        query=_QUERY,
        num_results=10,
        ft_search_field="text",
        filters=[
            Filter(field="parent_chunk_id", operator=Operator.MATCH, value=first_parent)
        ],
    )
    assert results
    for result in results:
        assert result["document"]["parent_chunk_id"] == first_parent
        assert result["document"]["ancestors"] == [first_parent]

    results = hs.semantic_search(
        collection_name=name,
        query=_QUERY,
        num_results=10,
        filters=[Filter(field="ancestors", operator=Operator.IN, value=[first_parent])],
    )
    assert results
    for result in results:
        assert first_parent in result["document"]["ancestors"]


def test_mixed_collections(hs: HybridSearch, tree_collection, legacy_collection):
    """A mixed (tree-ready + legacy) multi-collection query works with the
    per-search filter injection; an explicit tree filter on a legacy
    collection is rejected with an explicit 406."""
    tree_name, _ = tree_collection

    results = hs.hybrid_search(
        collection_name=f"{tree_name},{legacy_collection}",
        query=_QUERY,
        num_results=5,
        ft_search_field="text",
    )
    assert results
    for result in results:
        assert result["document"].get("chunk_level") != 1

    results = hs.hybrid_search(
        collection_name=f"{tree_name},{legacy_collection}",
        query=_QUERY,
        num_results=5,
        ft_search_field="text",
        filters=[Filter(field="file_id", operator=Operator.EQUAL, value=_TREE_FILE_ID)],
    )
    assert results
    for result in results:
        assert result["document"]["file_id"] == _TREE_FILE_ID

    with pytest.raises(InvalidRequest):
        hs.hybrid_search(
            collection_name=f"{tree_name},{legacy_collection}",
            query=_QUERY,
            num_results=5,
            ft_search_field="text",
            filters=[
                Filter(
                    field="parent_chunk_id",
                    operator=Operator.MATCH,
                    value=f"{_TREE_FILE_ID}_p0",
                )
            ],
        )


def test_legacy_ingest_into_tree_collection_is_searchable(
    hs: HybridSearch, tree_collection
):
    """Chunks ingested without the tree (no chunk_level field) must not be
    hidden by the injected parent-exclusion filter (`!=` keeps documents
    that do not carry the field)."""
    name, _ = tree_collection
    hs.create_document(name, setup_document("legacy_in_tree", _PDF_URL))
    results = hs.semantic_search(
        collection_name=name,
        query=_QUERY,
        num_results=10,
        filters=[
            Filter(field="file_id", operator=Operator.EQUAL, value="legacy_in_tree")
        ],
    )
    assert results
    for result in results:
        assert result["document"]["file_id"] == "legacy_in_tree"
        assert result["document"].get("chunk_level") != 1


def test_build_tree_on_legacy_collection_rejected(hs: HybridSearch, legacy_collection):
    """build_tree on a collection without the tree fields answers 406."""
    with pytest.raises(InvalidRequest):
        hs.create_document(legacy_collection, _tree_document())


def test_legacy_payload_unchanged(hs: HybridSearch, legacy_collection):
    """Without build_tree the endpoint answers `true` as before."""
    response = hs.create_document(
        legacy_collection,
        setup_document("legacy_doc_second", DEMO_DOCS["test_basket"]),
    )
    assert response is True
