from __future__ import annotations

import json
import re
from pathlib import Path

from eval.cuad import _CLAUSE_NATURAL_QUESTIONS, natural_query
from eval.datasets import DATASETS

_TEMPLATE = (
    'Highlight the parts (if any) of this contract related to "Renewal Term" '
    'that should be reviewed by a lawyer. Details: ["Renewal Term"]'
)


def test_natural_query_maps_known_clause_type():
    assert natural_query(_TEMPLATE) == (
        "How does this agreement renew after its initial term?"
    )


def test_natural_query_covers_all_41_clause_types():
    raw = json.loads(
        (
            Path(__file__).resolve().parent.parent / "eval/data/cache/cuad/CUAD_v1.json"
        ).read_text(encoding="utf-8")
    )
    types = set()
    for entry in raw["data"]:
        for para in entry["paragraphs"]:
            for qa in para["qas"]:
                match = re.search(r'related to "([^"]+)"', qa.get("question", ""))
                if match:
                    types.add(match.group(1))
    assert len(types) == 41
    for clause_type in types:
        assert clause_type in _CLAUSE_NATURAL_QUESTIONS


def test_natural_query_fallback_keeps_type_inline():
    unknown = 'Highlight the parts (if any) of this contract related to "Foo Bar" ...'
    assert natural_query(unknown) == 'What parts of this contract relate to "Foo Bar"?'


def test_natural_query_passthrough_without_template():
    assert natural_query("plain question?") == "plain question?"


def test_cuad_natural_dataset_is_registered():
    spec = DATASETS["cuad-natural"]
    assert spec.tier == DATASETS["cuad"].tier
    assert spec.load_docs is DATASETS["cuad"].load_docs
