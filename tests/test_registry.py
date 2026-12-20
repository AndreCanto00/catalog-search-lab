import psycopg
import pytest
from conftest import make_artifact

from catalog_search.artifacts import load_artifact
from catalog_search.config import Settings
from catalog_search.registry import Registry, RegistryError, migrate


@pytest.fixture
def registry(database):
    registry = Registry(database.url)
    yield registry
    registry.close()


def test_migrations_apply_once(database):
    with psycopg.connect(database.url) as connection:
        assert migrate(connection) == []
        assert connection.execute("SELECT name FROM migrations").fetchall() == [
            ("0001_registry.sql",)
        ]


def test_activation_history_and_rollback(tmp_path, registry):
    first, second = (make_artifact(tmp_path, seed=seed) for seed in (1, 2))
    assert registry.active_version() is None
    with pytest.raises(RegistryError, match="not registered"):
        registry.activate(first)
    for version in (first, second):
        registry.register(load_artifact(tmp_path, version))
        registry.register(load_artifact(tmp_path, version))
        registry.activate(version)
    assert registry.active_version() == second
    assert registry.rollback() == first
    assert registry.active_version() == first


def test_rollback_needs_an_earlier_version(tmp_path, registry):
    version = make_artifact(tmp_path)
    registry.register(load_artifact(tmp_path, version))
    registry.activate(version)
    with pytest.raises(RegistryError, match="no earlier version"):
        registry.rollback()


def test_product_metadata_belongs_to_a_version(tmp_path, registry):
    version = make_artifact(tmp_path)
    registry.register(load_artifact(tmp_path, version))
    assert registry.products(version, ["P0001", "missing"])["P0001"]["title"] == "Item 1"
    assert registry.products("f" * 16, ["P0001"]) == {}


def test_socket_url_with_placeholder_host_is_accepted_and_used(database):
    """The cloud secret has this form: the query parameter must win over the host part."""
    url = database.url.replace("@/", "@localhost/")
    settings = Settings(database_url=url)
    registry = Registry(settings.database_url.get_secret_value())
    assert registry.active_version() is None
    registry.close()
