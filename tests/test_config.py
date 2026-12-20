import subprocess
import sys

import pytest
from pydantic import ValidationError

from catalog_search.config import Settings


def test_local_defaults_need_no_credentials():
    assert Settings().environment == "local"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CATALOG_ENVIRONMENT", "production"),
        ("CATALOG_MAX_IMAGE_BYTES", "0"),
        ("CATALOG_MAX_IMAGE_PIXELS", "many"),
        ("CATALOG_DATABASE_URL", "mysql://u:hunter2@host/db"),
    ],
)
def test_invalid_values_fail_early_without_leaking(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as error:
        Settings()
    assert "hunter2" not in str(error.value)


def test_cloud_requires_explicit_targets(monkeypatch):
    monkeypatch.setenv("CATALOG_ENVIRONMENT", "cloud")
    with pytest.raises(ValidationError, match="database_url, gcp_project"):
        Settings()


def test_cloud_accepts_complete_settings_and_hides_password(monkeypatch):
    monkeypatch.setenv("CATALOG_ENVIRONMENT", "cloud")
    monkeypatch.setenv("CATALOG_GCP_PROJECT", "example")
    monkeypatch.setenv("CATALOG_DATABASE_URL", "postgresql://u:hunter2@host/db")
    assert "hunter2" not in repr(Settings())


def test_onnx_runtime_does_not_report_usage():
    code = "import os, catalog_search.exported; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout == "1\n"
