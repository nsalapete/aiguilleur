"""Smoke tests of the Streamlit demo. Skipped until a router has been trained."""

from __future__ import annotations

import pytest

from src.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "tfidf" / "policy.json").exists(),
                                reason="run `python -m src.training --router tfidf` first")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.checkbox[0].uncheck()  # do not load any language model
    return app


def test_routing_a_prompt(app):
    app.button[0].click().run()
    assert not app.exception
    assert any(s.value.startswith("Sent to:") for s in app.subheader)


def test_empty_prompt_is_reported(app):
    app.text_area[0].set_value("   ")
    app.button[0].click().run()
    assert not app.exception
    assert app.warning
