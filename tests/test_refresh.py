import os
from unittest.mock import Mock, patch

import pytest
import requests

from scripts import refresh


def test_secrets_and_precedence():
    with patch.dict(
        os.environ,
        {
            "STREAMLIT_SECRETS_TOML": 'FRED_API_KEY="a"\nTIINGO_API_KEY="b"',
            "TIINGO_API_KEY": "c",
        },
        clear=True,
    ):
        assert refresh.credentials() == ["c", "a"]


def test_http_error_is_sanitized():
    session = Mock()
    session.get.side_effect = requests.RequestException("private-test-value")
    with patch.object(refresh.time, "sleep"), pytest.raises(RuntimeError) as err:
        refresh.request_json(session, "example", "ETF", {})
    assert "private-test-value" not in str(err.value)


def test_partial_download_never_replaces_files(tmp_path):
    (tmp_path / "data").mkdir()
    with (
        patch.object(refresh, "credentials", return_value=("a", "b")),
        patch.object(refresh, "prices", side_effect=ValueError("incomplete")),
        pytest.raises(ValueError),
    ):
        refresh.refresh(tmp_path)
    assert not list((tmp_path / "data").rglob("*.parquet"))
