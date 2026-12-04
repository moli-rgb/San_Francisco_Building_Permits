"""The Streamlit app has to render without raising."""

from __future__ import annotations

import pathlib

import pytest

from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "streamlit_app.py"

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "app_options.json").exists(),
    reason="run python -m scripts.build_app_options first",
)


def test_app_renders_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()

    assert not at.exception
    assert at.title[0].value == "How long will this permit take?"


def test_estimating_from_the_form_produces_numbers():
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()

    at.button[0].click().run()

    assert not at.exception
    assert len(at.metric) >= 3
