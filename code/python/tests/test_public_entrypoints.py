"""Check the release CLI routing without starting construction or verification."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CODE = Path(__file__).resolve().parents[2]
MESH = CODE / "data/synthetic/identity_square.obj"


class EntryPointTests(unittest.TestCase):
    def test_plans(self):
        # Plans only need a path to an existing file. No native build is required.
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("conditioned", "standalone"):
                for mode in ("fixed-budget", "texture-size"):
                    with self.subTest(method=method, mode=mode):
                        output = Path(tmp) / f"{method}-{mode}"
                        entry = CODE / f"run_{method}.py"
                        command = [
                            sys.executable, "-B", str(entry), "--mode", mode,
                            "--mesh", str(MESH), "--resolution", "1024",
                            "--executable", sys.executable, "--output", str(output),
                        ]
                        result = subprocess.run(command, cwd=tmp, capture_output=True, text=True, check=True)
                        plan = json.loads(result.stdout)
                        self.assertEqual((plan["method"], plan["mode"]), (method, mode))
                        self.assertEqual(plan["gutter_px"], 4)
                        self.assertFalse(output.exists())

    def test_dedicated_entry_cannot_switch_method(self):
        for method, other in (("conditioned", "standalone"), ("standalone", "conditioned")):
            for option in (["--method", other], [f"--method={other}"], ["--meth", other]):
                with self.subTest(method=method, option=option):
                    cmd = [
                        sys.executable, "-B", str(CODE / f"run_{method}.py"), "--mode", "texture-size",
                        "--mesh", str(MESH), "--resolution", "1024", "--executable", sys.executable,
                        "--output", "unused-plan-only", *option,
                    ]
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertRegex(result.stderr, r"omit --method|unrecognized arguments: --meth")


if __name__ == "__main__":
    unittest.main()
