from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from occtetheart import acdc
from occtetheart.__main__ import COMMANDS


class Workflows(unittest.TestCase):
    def test_routes(self):
        for script in COMMANDS.values():
            self.assertTrue((Path(__file__).resolve().parents[1] / script).is_file())

    def test_dice_same_domain(self):
        values = acdc.extract_dice({"initial_hard_dice_score_roi": .6, "hard_dice_score": .8})
        self.assertIsNone(values["hard_dice_improvement"])

    def test_batch(self):
        for profile, block in (("acdc", 8), ("ghd", 12)):
            with self.subTest(profile=profile), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)
                data, output = root / "data", root / "results"
                patient = data / "p1"
                patient.mkdir(parents=True)
                (patient / ("c1" + acdc.LABEL_SUFFIX)).touch()
                (patient / ("c1" + acdc.MESH_SUFFIXES[profile])).touch()
                runner = root / "trainer.py"
                args = ["batch", "--data-root", str(data), "--output-root", str(output),
                        "--train-script", str(runner), "--adaptive-support"]
                file = output / "p1" / "c1" / acdc.CASE_SUMMARY_NAME
                with patch.object(sys, "argv", args):
                    runner.write_text("raise SystemExit(3)")
                    with self.assertRaises(SystemExit):
                        acdc.main(profile)
                    self.assertEqual(json.loads(file.read_text())["status"], "failed")
                    runner.write_text("""from pathlib import Path
import sys
args = sys.argv
path = Path(args[args.index('--model-path') + 1]) / 'training_summary.json'
path.write_text('{"hard_dice_score":0.81}')
""")
                    acdc.main(profile)
                    result = json.loads(file.read_text())
                    self.assertEqual(result["status"], "completed")
                    cmd = result["command"]
                    self.assertEqual(cmd[cmd.index("--block-size")+1], str(block))
                    self.assertIn("--adaptive-support", cmd)
                    runner.write_text("raise SystemExit(3)")
                    acdc.main(profile)  # Existing success must not re-run.
                    args.extend(["--iterations", "1"])
                    with self.assertRaises(ValueError):
                        acdc.main(profile)
                    args.append("--overwrite")
                    runner.write_text("pass")
                    with self.assertRaises(SystemExit):
                        acdc.main(profile)  # Stale training_summary.json cannot count.
