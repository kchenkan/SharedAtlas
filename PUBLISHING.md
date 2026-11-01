# Use this folder on GitHub

This directory is prepared as the root of a standalone repository. Keep the source layout intact: the public programs resolve their build/Python/configuration paths relative to `code/`, not to the original author's workspace.

## Repository

Upload or commit this folder's contents to a repository you control. `README.md` is the repository landing page. All project links use local relative paths. The numerical results and source/data provenance are already included; there are no invented repository URLs, paper DOIs, or publication-venue claims.

The original project snapshot does not specify a repository-wide source-code license. `LICENSE_NOTICE.md` records that status and the distinction from upstream dependency and dataset terms. This preparation does not assign a new license on the authors' behalf.

## GitHub Pages

`index.md` includes the same Markdown landing page so the repository and site share one source of wording and numbers. `_config.yml` selects GitHub Pages' supported Cayman theme and relative-link/Markdown helpers.

In repository **Settings → Pages**, select the intended publishing source. For branch publishing, choose the branch containing these files and its root directory. GitHub Pages recognizes `index.md` as an entry file. GitHub Actions can also provide the build/deployment workflow.

See GitHub's official [site-creation instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site) and [Jekyll/theme instructions](https://docs.github.com/en/pages/setting-up-a-github-pages-site-with-jekyll/adding-a-theme-to-your-github-pages-site-using-jekyll). No repository or site has been created by this local preparation, and no site build has been run here.

## Maintain the snapshot

- Edit `README.md` for the project-page narrative; `index.md` includes it.
- Keep result numbers tied to `results/final_records.json` and the full-precision `table_*.json` exports.
- Keep the current Table 3 until a separate, explicitly approved publication update replaces it. The live follow-up ablation is not part of this snapshot.
- New algorithm executions belong in new output directories with their own metrics and complete costs. Preserve every failed or inconclusive attempt.
- Raw third-party assets are not in this repository package. Use the input manifest and acquisition workflow rather than committing a local dataset directory.
