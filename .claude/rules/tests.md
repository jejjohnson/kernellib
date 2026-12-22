---
paths:
  - "tests/**"
---

# Tests

## What enforces them

| Test | Enforces |
|---|---|
| `tests/test_kernels.py` (`ZOO`, `TestZoo`) | Every kernel vs `functional`, symmetry, PSD, `diag`, pointwise-vs-Gram, gradients, `jit` / `vmap`; defaults match pyrox-gp |
| `tests/spectral/test_density.py`, `test_feature_maps.py` | Spectral densities (closed form, Bochner, sampler), feature maps (`RANDOM_MAPS`) |
| `tests/test_public_api.py` | `__all__` sorted, unique, importable; `SUBMODULES`; `py.typed`; version |
| `tests/test_imports.py` (slow) | `import kernellib` loads no numpyro / sklearn / pynndescent / numba / pipekit / optax |
| `tests/sklearn/test_estimator_checks.py` (integration) | Every adapter passes scikit-learn's `check_estimator` |
| `tests/test_capabilities.py` (integration) | `docs/api/capabilities.md` is current; no name bound to two objects |
| `tests/test_build_docs.py` | The docs pipeline's link rewriting and checks; `API_PORT` matches `docs/myst.yml` |
| `tests/test_plugin_skill.py` | The downstream plugin's names exist; its worked example runs (slow) |
| `--doctest-modules` | Every docstring example runs |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (heavy numerics, `jit`+`grad`+`vmap` sweeps, Monte Carlo / RFF-convergence checks). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, such as scikit-learn `check_estimator`, an optional backend, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label (add it when a kernel, feature map or estimator changes) | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`, a ratchet that is never lowered to make a PR pass. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Tests that assert on random draws

- **Incidental randomness** (any draw would do): pin the key
  (`jax.random.key(0)`) or use the `getkey` fixture.
- **Sampling behaviour under test** (an RFF Gram converging to the exact
  Gram, a randomized HSIC converging to the dense one): bound the estimator
  by its own sampling distribution and say in a comment where the bound came
  from (see `tests/spectral/test_feature_maps.py`,
  `tests/dependence/test_permutation.py`).
