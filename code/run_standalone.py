"""Standalone SharedAtlas public entrypoint; explicit opt-in for execution."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if any(arg.partition("=")[0] == "--method" for arg in sys.argv[1:]):
        raise SystemExit("This entrypoint selects Standalone SharedAtlas; omit --method")
    if sys.argv[1:2] != ["verify"]:
        sys.argv[1:1] = ["--method", "standalone"]
    runpy.run_path(str(Path(__file__).with_name("release_runner.py")), run_name="__main__")
