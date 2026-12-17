"""Check the numeric rows of Supplementary Tables S21 to S26."""

import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "figures/validation_tables.py"


def data_rows(tex):
    return [
        s.strip()
        for s in tex.splitlines()
        if "&" in s and re.search(r"\d+\.\d+", s)
    ]


class RevisionTables(unittest.TestCase):
    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--out",
                    str(out),
                ],
                check=True,
            )
            tables = sorted(out.glob("*.tex"))
            self.assertEqual(
                [t.name.split("_")[0] for t in tables],
                ["s21", "s22", "s23", "s24", "s25a", "s25b", "s26a", "s26b"],
            )
            self.assertTrue((out / "s24_donor_pairs_notes.txt").is_file())
            rows = [
                row for table in tables for row in data_rows(table.read_text())
            ]
            self.assertEqual(len(rows), 264)
            # SHA-256 of the ordered, stripped LaTeX data rows in the supplement.
            digest = hashlib.sha256("\n".join(rows).encode()).hexdigest()
            self.assertEqual(
                digest,
                "f1d563e688d4f76b0bf810d02c68c7df3586ec7d77b7c3616f0b6c93f5db26c6",
            )
