import json
import unittest
from pathlib import Path

from predictions import cli_format


class CliFormatTest(unittest.TestCase):
    def test_percentages_and_missing_values(self):
        self.assertEqual(cli_format.pct(0.5468), "54.7%")
        self.assertEqual(cli_format.pct(None), "n/a")
        self.assertEqual(cli_format.pct(True), "n/a")
        self.assertEqual(cli_format.hit_rate(80), "80%")

    def test_rows_align_with_header_on_real_board(self):
        board = Path(cli_format.__file__).parent / "2026-03-31" / "2026-03-31_full_board.json"
        legs = json.loads(board.read_text())[:20]
        header_width = len(cli_format.LEG_HEADER)
        for leg in legs:
            row = cli_format.leg_row(leg)
            self.assertEqual(len(row), header_width)
            self.assertTrue(row.endswith("%") or row.endswith("n/a"))

    def test_incomplete_leg_does_not_crash(self):
        row = cli_format.leg_row({"player": "A Very Long Player Name Indeed", "stat": "pts"})
        self.assertIn("n/a", row)
        self.assertNotIn("lock", cli_format.DISCLAIMER.lower())


if __name__ == "__main__":
    unittest.main()
