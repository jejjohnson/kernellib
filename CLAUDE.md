# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Subagents** (`.claude/agents/`), both read-only, both used by
  `kernellib-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/api/capabilities.md` (kernellib, gaussx, functax)?
  - `numerics-reviewer`: gradients at coincident points, traced control
    flow, dtypes, densified matrix-free paths, false tags, PRNG misuse,
    silent non-convergence.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
