import tempfile
import unittest
from pathlib import Path

from wmgen.v5_stage import soup_sources


class SoupSourcesTest(unittest.TestCase):
    def test_last_checkpoints_up_to_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for s in range(16500, 24001, 500):
                (run / f"adapter_{s:06d}.pt").touch()
            got = [p.name for p in soup_sources(run, 24000, 500, 4)]
            self.assertEqual(got, ["adapter_022500.pt", "adapter_023000.pt", "adapter_023500.pt", "adapter_024000.pt"])
            with self.assertRaises(SystemExit):
                soup_sources(run, 32000, 500, 4)


if __name__ == "__main__":
    unittest.main()
