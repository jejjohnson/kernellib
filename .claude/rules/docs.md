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
| Prose — home, guides, notebooks, roadmap | mystmd | `docs/*.md`, `docs/guide/`, `docs/notebooks/`, `docs/roadmap/` | `/` |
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
  basenames unique across `docs/guide/` and `docs/notebooks/`.
- **API pages** (`docs/api/*.md`) are Zensical: hand-written prose plus one
  `::: kernellib.<Name>` per object, `!!!` admonitions.
- **Notebooks** in `docs/notebooks/` are executed `.ipynb` files with outputs
  committed (mystmd does not re-execute them). Author in jupytext percent
  format, execute, delete the `.py`, and add the notebook to the `toc` in
  `docs/myst.yml`. Full standards:
  `.github/instructions/docs-examples.instructions.md`.
