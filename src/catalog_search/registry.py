"""PostgreSQL registry: product metadata, validated artifacts and the activation history."""

from collections.abc import Sequence
from importlib.resources import files
from typing import Any, Literal

from psycopg import Connection
from psycopg.errors import UndefinedTable
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from catalog_search.artifacts import Artifact

MIGRATION_LOCK = 7_210_001  # arbitrary advisory lock number for this application
ACTIVE = "SELECT version FROM activations ORDER BY id DESC LIMIT 1"


class RegistryError(RuntimeError):
    """The requested activation change is not allowed."""


def migrate(connection: Connection[Any]) -> list[str]:
    """Apply pending migrations in one transaction and return their names."""
    applied = []
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
        connection.execute("CREATE TABLE IF NOT EXISTS migrations (name text PRIMARY KEY)")
        done = {row[0] for row in connection.execute("SELECT name FROM migrations")}
        folder = files("catalog_search") / "migrations"
        for script in sorted(folder.iterdir(), key=lambda item: item.name):
            if script.name.endswith(".sql") and script.name not in done:
                connection.execute(script.read_text().encode())
                connection.execute("INSERT INTO migrations VALUES (%s)", (script.name,))
                applied.append(script.name)
    return applied


class Registry:
    def __init__(self, url: str, timeout: float = 2.0) -> None:
        self.pool = ConnectionPool(
            url,
            min_size=1,
            max_size=10,
            timeout=timeout,
            open=False,
            check=ConnectionPool.check_connection,
            kwargs={
                "connect_timeout": max(2, round(timeout)),
                "options": f"-c statement_timeout={round(timeout * 1000)}",
            },
        )
        self.pool.open()

    def close(self) -> None:
        self.pool.close()

    def active_version(self) -> str | None:
        """Return the active version, or None before the first activation or the first migration."""
        try:
            with self.pool.connection() as connection:
                row = connection.execute(ACTIVE).fetchone()
        except UndefinedTable:
            return None
        return row[0] if row else None

    def register(self, artifact: Artifact) -> None:
        """Store a validated artifact with its products. Registering twice has no effect."""
        with self.pool.connection() as connection:
            connection.execute("SET LOCAL statement_timeout = 60000")
            inserted = connection.execute(
                "INSERT INTO artifacts (version, metadata) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (artifact.version, artifact.metadata.model_dump_json()),
            )
            if not inserted.rowcount:
                return
            with (
                connection.cursor() as cursor,
                cursor.copy(
                    "COPY products (version, product_id, title, product_type, image_path) "
                    "FROM STDIN"
                ) as copy,
            ):
                for item in artifact.items:
                    copy.write_row(
                        (
                            artifact.version,
                            item.product_id,
                            item.title,
                            item.product_type,
                            item.image_path,
                        )
                    )

    def activate(self, version: str) -> None:
        self._append(version, "activate")

    def rollback(self) -> str:
        """Return to the most recent different version and report it."""
        with self.pool.connection() as connection:
            self._lock(connection)
            row = connection.execute(
                f"SELECT version FROM activations WHERE version <> ({ACTIVE}) "  # noqa: S608
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RegistryError("There is no earlier version to roll back to")
            connection.execute(
                "INSERT INTO activations (version, reason) VALUES (%s, 'rollback')", row
            )
        return str(row[0])

    def products(self, version: str, ids: Sequence[str]) -> dict[str, dict[str, str]]:
        with self.pool.connection() as connection, connection.cursor(row_factory=dict_row) as rows:
            rows.execute(
                "SELECT product_id, title, product_type, image_path FROM products "
                "WHERE version = %s AND product_id = ANY(%s)",
                (version, list(ids)),
            )
            return {row["product_id"]: row for row in rows}

    def _append(self, version: str, reason: Literal["activate", "rollback"]) -> None:
        with self.pool.connection() as connection:
            self._lock(connection)
            known = connection.execute("SELECT 1 FROM artifacts WHERE version = %s", (version,))
            if known.fetchone() is None:
                raise RegistryError(f"Artifact {version} is not registered")
            connection.execute(
                "INSERT INTO activations (version, reason) VALUES (%s, %s)", (version, reason)
            )

    @staticmethod
    def _lock(connection: Connection[Any]) -> None:
        # Two operators must not choose a rollback target from the same history.
        connection.execute("LOCK TABLE activations IN SHARE ROW EXCLUSIVE MODE")
