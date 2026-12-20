"""Small negative test. No downloads, compiler, GPU or real cache needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import build


class CacheTest(unittest.TestCase):
    def test_offline_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=build.ROOT) as temp:
            folder = Path(temp)
            entry = {"url": "https://huggingface.co/test", "size": 3, "sha256": "0"*64}
            with patch.object(build, "CACHE", folder), patch.object(build, "manifest", return_value={"sample": entry}), \
                    patch.object(build, "urlopen", side_effect=AssertionError("unexpected download")):
                with self.assertRaisesRegex(SystemExit, "Missing offline input"):
                    build.fetch(True)
                (folder / "sample").write_bytes(b"bad")
                with self.assertRaisesRegex(SystemExit, "Bad cached input"):
                    build.fetch(False)


if __name__ == "__main__":
    unittest.main()
