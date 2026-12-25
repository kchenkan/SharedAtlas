# Maintaining the project page

The [repository README](README.md) is also the source for the GitHub Pages landing page. [`index.md`](index.md) includes it, and [`_config.yml`](_config.yml) selects the Cayman theme. To publish with GitHub Pages, choose the branch and root directory under **Settings → Pages**. See the [GitHub Pages guide](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site).

- Keep the two entry points, their reference-packer requirements, and the [reproduction guide](code_docs/REPRODUCTION.md) in sync.
- Run `python results/render_tables.py` to print the Markdown for [Tables 1–3](results/TABLES.md) from the checked-in JSON. The full-precision exports and their manifest preserve the paper results.
- Keep the [BibTeX entry](docs/SharedAtlas.bib), [citation page](docs/CITATION.md), README, and [GitHub citation metadata](CITATION.cff) consistent.
- The [MIT License](LICENSE) covers the SharedAtlas code and documentation. Keep third-party models, textures, and experimental outputs outside the release. The [data guide](data/README.md) uses ignored directories for local inputs and new runs.
