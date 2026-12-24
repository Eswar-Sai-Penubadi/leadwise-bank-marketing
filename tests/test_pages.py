import pytest
from streamlit.testing.v1 import AppTest

from src.prepare import MODEL


def test_entry():
    assert not AppTest.from_file("app.py", default_timeout=40).run().exception


@pytest.mark.skipif(
    not MODEL.exists(), reason="train on the official UCI archive first"
)
def test_navigation():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    assert len(at.radio[0].options) == 8
    for page in at.radio[0].options:
        at.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
        assert at.title[0].value == page
