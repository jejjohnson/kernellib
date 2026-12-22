# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

kernellib is kernels and scalable kernel methods for JAX. It sits between
[gaussx](https://github.com/jejjohnson/gaussx) (structured operators,
solvers, preconditioners) and [pyrox-gp](https://github.com/jejjohnson/pyrox)
(GP models with NumPyro priors), and owns everything with a kernel in it:
kernel functions and composition, spectral densities and feature maps,
kernel operators, kernel ridge regression (KRR, Falkon, EigenPro),
dependence measures (HSIC, CKA, MMD), graphs and graph kernels, kernel
decompositions and kernel derivatives. pyrox-gp and pyrox-lgm build on it,
so **kernellib is a library of primitives**: new code composes what is here,
and anything genuinely new lands where the next person will find it.

The full design is `design_docs/kernellib/architecture.md`; read it before
adding a module, but where it disagrees with the code, the code (and the
decision log at the end of the design doc) wins — several early sketches
there (`sample_frequencies(key, n)`, `fit(kernel)`, a richer `_testing.py`)
were superseded.

It is one package, `src/kernellib/`; the public API is `kernellib.__all__`,
plus `kernellib.functional` and the opt-in `kernellib.sklearn`.

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

Dependencies point one way, 0 → 1 → 2. The two exceptions are lazy
in-function imports in `_kernels/_feature.py` and `_kernels/_residual.py`
(layer-0 kernels built from layer-1 feature maps); don't add more.

### Boundaries

- **kernellib never imports `numpyro`**, and `import kernellib` loads none of
  scikit-learn, pynndescent, numba, pipekit, pipekit-train or optax
  (`tests/test_imports.py`, slow tier). The opt-in exceptions:
  `kernellib.sklearn` (extra `kernellib[sklearn]`; never imported from the
  core) and the neighbour backends of
  `nearest_neighbors(backend="pynndescent" | "sklearn")` (extras
  `kernellib[neighbors]` / `kernellib[sklearn]`), which import their library
  inside the function, only when chosen, and name the extra if it is missing.
- **gaussx never imports kernellib.** gaussx is kernel-agnostic linear
  algebra; anything with a kernel in it lives here. Use gaussx's public API
  only — copy a small private helper rather than import a gaussx `_` module.
- **functax** supplies bases, sphere geometry, quadrature and interpolation
  schemes (`functax.basis.<family>`, `functax.geometry`, `functax.quad`,
  `functax.interp`); don't duplicate them. functax never imports kernellib:
  `to_functax_kernel` hands a kernel to `functax.interp.RBF` / `Kriging`.
  Drawing random frequencies stays here: it is sampling from a kernel's
  spectral law.
- **pyrox owns priors, guides and NumPyro.** Hyperparameters here are plain
  array fields with no transforms, priors or constraints; kernel defaults
  match pyrox-gp's (`tests/test_kernels.py::test_defaults_match_pyrox_gp`),
  and breaking changes go through a deprecation, because the pin cascade
  runs gaussx → kernellib → pyrox-gp → pyrox-nn.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, Reuse before you write, The contracts, Python |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md)
   lists every public name in `kernellib`, `kernellib.functional` and
   `kernellib.sklearn`, grouped by defining module, with a one-line summary;
   then gaussx and functax's bases, geometry, quadrature and interpolation. It is generated
   (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`.
2. **If it is missing, add it at its layer**, in the subpackage that owns the
   concept; a helper two modules need goes in the owning subpackage (or
   `_einx.py` / `_testing.py`), not inline in one caller.
3. **One object, one name.** The deliberate exceptions are the matrix-level
   `kernellib.functional.hsic` / `mmd_squared` next to the kernels-and-data
   `kernellib.hsic` / `mmd_squared`, and the `kernellib.sklearn` adapters named
   like the core objects they wrap.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

Downstream users get kernellib's guidance through the Claude Code plugin in
`plugins/kernellib/` (published by `.claude-plugin/marketplace.json`) and
`docs/llms.txt` (copied to the site root by `scripts/build_docs.py`); see
`docs/agents.md`. When the public API or the headline usage changes, update
`plugins/kernellib/skills/kernel-methods-with-kernellib/` too:
`tests/test_plugin_skill.py` runs its worked example (slow tier) and checks
that every `kl.X` / `gaussx.X` it and the plugin reviewer name still
exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier: unmarked tests and doctests (no coverage)
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier
uv run poe test-cov             # every tier with coverage
uv run poe lint                 # ruff check .   (entire repo, incl. notebook cells)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check src/kernellib scripts
uv run poe capabilities         # regenerate docs/api/capabilities.md
uv run poe docs-api             # API reference only (Zensical, strict; fast, no Node)
uv run poe docs                 # both halves + link check (needs mystmd: npm install -g mystmd)
```

Run one test with `uv run pytest tests/test_kernels.py -k RBF -v` (from the
root, so `tests/conftest.py` applies; `pytest src/kernellib/...` alone skips
it).

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` (unit tier + doctests) and `uv run poe test-docs`; `uv run poe test-extended` too when your change touches code the slow and integration tiers cover.
2. `uv run --group lint ruff check .` — the **entire** repo, which includes
   `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`src/kernellib` and `scripts`).
5. After changing a public API: `uv run poe capabilities`, the `docs/api` page and
   the `docs/api/index.md` row.
6. After changing docs: `uv run poe docs-api` at least; `uv run poe docs` when prose,
   notebooks or cross-references changed.
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- Never push to or merge into `main` unless explicitly told to ("push to
  main", "merge to main"). Work on a feature branch, commit locally, and push
  only when asked. "Merge the branch" means push the feature branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(spectral): add …`); CI validates PR titles. Types:
  `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`,
  `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** Read it
  first; only append checklist items or update their status (or fix a
  Conventional Commits violation in the title).
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the
  label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.
- A comment of the Copilot or Codex reviewer is also hidden once its thread is resolved (the `hide-bot-comments` skill); a person's comment never is.

## Plans

Plans go in `.plans/` (gitignored, never committed); track work in GitHub
issues. Long-lived design references the code must agree with go in
`design_docs/`. There are two exceptions, both of which the maintainer chose
to render in the docs. The published cross-repo roadmap in `docs/roadmap/`
(PR #92) holds proposals, not shipped features, and says so on every page.
The contents of the tutorial series in `docs/notebooks/tutorials.md` (PR #341)
list notebooks before they are written, and give every row its status
(exists, port, new). Work from either is still tracked as GitHub issues.
