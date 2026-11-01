# SharedAtlas programs

This is the build root for the two method variants. Use `run_conditioned.py` or `run_standalone.py`, or select the method explicitly in `release_runner.py`. Each supports `fixed-budget` and `texture-size`; the common `verify` subcommand performs separate actual-output checks.

See [the four-route reproduction guide](../code_docs/REPRODUCTION.md), [input data](../data/README.md), and [recorded results](../results/README.md). The supporting Python tools are source/provenance utilities, not permission to launch an old experiment coordinator. No frozen experiment data or native executable is copied into this directory.

Builds use the included `CMakeLists.txt`, `cpp/` and Python source tree. The original numerical sources are retained byte-for-byte; the new wrapper applies counted administrative adaptations in private namespaces. Installing the package includes SciPy in addition to the original NumPy/Pillow/OpenCV/FLIP dependencies needed for RGB8 fitting.

The small `data/synthetic/` OBJ examples are separate from the paper benchmark. Start without `--execute` to inspect a plan, then deliberately opt into a new construction in a new output directory. Native compilation and the complete cost observer are described in the guide.
