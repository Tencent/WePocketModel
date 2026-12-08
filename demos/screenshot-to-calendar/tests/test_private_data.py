import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from calendar_store import CalendarStore


@unittest.skipUnless(os.name == "nt", "Windows DACL protection")
class WindowsPrivateDataTests(unittest.TestCase):
    def test_new_private_directory_and_inherited_database_acl(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CalendarStore(Path(temporary) / "private")
            CalendarStore(store.path.parent)
            self.assertTrue(store.path.is_file())

    def test_broad_directory_grant_rejected_without_rewriting_acl(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "public"
            directory.mkdir(mode=0o700)
            subprocess.run(
                ["icacls", str(directory), "/grant", "*S-1-1-0:(OI)(CI)(RX)"],
                check=True,
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            with self.assertRaises(ValueError):
                CalendarStore(directory)
            self.assertFalse((directory / "calendar.sqlite3").exists())

    def test_broad_existing_file_grant_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CalendarStore(Path(temporary) / "private")
            subprocess.run(
                ["icacls", str(store.path), "/grant", "*S-1-1-0:(R)"],
                check=True,
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            with self.assertRaises(ValueError):
                CalendarStore(store.path.parent)
            self.assertTrue(store.path.is_file())

    def test_inherit_only_grants_cannot_expose_future_sidecars(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CalendarStore(Path(temporary) / "private")
            for args in [
                [str(store.path), "/inheritance:d"],
                [str(store.path.parent), "/grant", "*S-1-1-0:(OI)(CI)(IO)(R)"],
            ]:
                subprocess.run(
                    ["icacls", *args],
                    check=True,
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            with self.assertRaises(ValueError):
                CalendarStore(store.path.parent)


if __name__ == "__main__":
    unittest.main()
