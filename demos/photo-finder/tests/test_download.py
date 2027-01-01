import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import download


class TqdmToProgressTests(unittest.TestCase):
    def test_progress_bar_supports_context_manager_and_resume_offset(self):
        with patch.object(download, "set_progress") as set_progress:
            with download._TqdmToProgress(total=100, initial=40) as bar:
                bar.update(10)
            set_progress.assert_called_with(model={"done_bytes": 50, "total_bytes": 100})

    def test_progress_bar_accepts_xet_postfix_callbacks(self):
        bar = download._TqdmToProgress(total=100)
        bar.set_postfix_str("1.0MB/s")
        bar.set_postfix(speed="1.0MB/s")


if __name__ == "__main__":
    unittest.main()
