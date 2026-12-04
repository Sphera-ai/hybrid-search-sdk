from __future__ import annotations

from eval.cli import build_parser
from hybridsearch.models import Preprocessing


def test_preprocessing_contextual_default_off():
    assert Preprocessing().contextual is False


def test_cli_contextual_default_off():
    assert build_parser().parse_args([]).contextual is False


def test_cli_contextual_flag_enables():
    assert build_parser().parse_args(["--contextual"]).contextual is True
