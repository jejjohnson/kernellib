---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

The docs are built by **two tools** and deployed as one site
(`docs/README.md` has the rationale); `docs.yml` builds them on every PR and
`pages.yml` deploys from `main`.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, guides, notebooks, roadmap | mystmd | `docs/*.md`, `docs/guide/`, `docs/kern/`, `docs/notebooks/`, `docs/roadmap/` | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` | `/reference/` |

`scripts/build_docs.py` (`uv run poe docs`) builds the API half, serves it on port
8910 so mystmd can read its `objects.inv`, builds the prose half with
`--strict`, assembles both into `public/`, rewrites the API URLs and checks
every internal link. mystmd is a Node CLI (`npm install -g mystmd`), not a uv
dependency; `uv run poe docs-api` needs neither.

- **Prose is MyST Markdown**, not MkDocs-Material: `:::{note}` /
  `:::{tab-set}` / `:::{dropdown}` directives. Cross-reference the API with
  `xref:` and the **top-level** name: [`RBF`](xref:api#kernellib.RBF), never
  `kernellib._kernels.RBF`. A missing target fails `myst build --strict`.
- **URLs are flat**: mystmd derives a page's URL from its basename
  (`guide/architecture.md` → `/architecture/`, underscores → hyphens), so keep
  basenames unique across `docs/guide/`, `docs/kern/` and `docs/notebooks/`.
- **Tutorial pages** (`docs/kern/kern_<name>.md`) are MyST pages with live
  figures (`{anywidget}`). The template and the skill `myst-tutorial` are in
  [geoknowledge](https://github.com/jejjohnson/geoknowledge). The figures and
  every number come from geobench's `reports/kern-*/`, whose README names the
  command that copies `<name>.mjs` to `docs/kern/figures/`: change them there,
  never here. `tests/test_tutorial_pages.py` checks that every figure a page
  asks for exists. A new page goes into the `toc` of `docs/myst.yml` under its
  chapter and into both lists of `docs/notebooks/tutorials.md`.
- **API pages** (`docs/api/*.md`) are Zensical: hand-written prose plus one
  `::: kernellib.<Name>` per object, `!!!` admonitions.
- **Notebooks** in `docs/notebooks/` are executed `.ipynb` files with outputs
  committed (mystmd does not re-execute them). Author in jupytext percent
  format, execute, delete the `.py`, and add the notebook to the `toc` in
  `docs/myst.yml`. Full standards:
  `.github/instructions/docs-examples.instructions.md`.
