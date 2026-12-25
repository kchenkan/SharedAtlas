"""SharedAtlas public entrypoint; plan-only unless --execute is explicit."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if any(arg.partition("=")[0] == "--method" for arg in sys.argv[1:]):
        raise SystemExit("This entrypoint selects conditioned SharedAtlas; omit --method")
    if sys.argv[1:2] != ["verify"]:
        sys.argv[1:1] = ["--method", "conditioned"]
    runpy.run_path(str(Path(__file__).with_name("release_runner.py")), run_name="__main__")
