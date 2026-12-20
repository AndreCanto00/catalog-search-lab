import json
import tempfile
import unittest
from pathlib import Path

from catalog_search.core import SearchIndex, build_snapshot


class SnapshotTests(unittest.TestCase):
    def test_build_search_update_and_rollback(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            catalog, store = root / "catalog.json", root / "index"
            catalog.write_text(json.dumps([{"id": "a", "title": "Blue lamp"}]))
            first = build_snapshot(catalog, store)
            index = SearchIndex(store)
            self.assertEqual(index.search("lamp")["results"][0]["id"], "a")
            catalog.write_text(json.dumps([{"id": "b", "title": "Green lamp"}]))
            second = build_snapshot(catalog, store)
            self.assertNotEqual(first, second)
            index.reload()
            self.assertEqual(index.search("lamp")["results"][0]["id"], "b")
            (store / "CURRENT").write_text(first)
            index.reload()
            self.assertEqual(index.search("lamp")["results"][0]["id"], "a")

    def test_failed_build_does_not_change_live_version(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            catalog, store = root / "catalog.json", root / "index"
            catalog.write_text(json.dumps([{"id": "a", "title": "Lamp"}]))
            first = build_snapshot(catalog, store)
            catalog.write_text(
                json.dumps([{"id": "a", "title": "Lamp"}, {"id": "a", "title": "Chair"}])
            )
            with self.assertRaises(ValueError):
                build_snapshot(catalog, store)
            self.assertEqual((store / "CURRENT").read_text(), first)


if __name__ == "__main__":
    unittest.main()
