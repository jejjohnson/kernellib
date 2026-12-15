# Contributing

This page documents the label taxonomy, epic model, and issue conventions used in this project.

---

## Label Taxonomy

Every issue carries exactly one `type:*`, one or more `area:*`, at most one `layer:*`, one `wave:*`, and one `priority:*`.

| Scope | Labels |
|---|---|
| **Type** | `type:epic`, `type:feature`, `type:design`, `type:refactor`, `type:chore`, `type:docs`, `type:bug`, `type:research` |
| **Kind** | `docs:fix`, `docs:tutorial`, `research:survey`, `research:experiment` — the second label on a docs or research issue |
| **Area** | `area:engineering`, `area:testing`, `area:docs`, `area:code` — extend per project (e.g. `area:algorithmic`, `area:integration`) |
| **Layer** | `layer:0-primitives`, `layer:1-components`, `layer:2-models` — only if the project has a formal layer stack |
| **Wave** | `wave:0`, `wave:1`, `wave:2`, … — release-scoped phases (add `wave:N-<slug>` variants for descriptive labels) |
| **Priority** | `priority:p0` (blocker), `priority:p1` (high), `priority:p2` (normal) |

Bootstrap the standard set on a fresh repo:

```bash
uv run poe gh-labels
```

The script lives at `.github/scripts/create-labels.sh`. Edit the hard-coded `create …` entries in the script to customise `area:*`, `layer:*`, and `wave:*` for the project, then re-run — the script is idempotent.

---

## Epics

An epic (`type:epic`) groups issues that ship together. Its children are native sub-issues, and an epic can sit under another epic, so a roadmap is an epic whose children are epics. The body says why the issues ship together, why they run in the order they do, and the gates between steps; it does not list the children, because the Sub-issues panel already does.

A feature that belongs to a larger piece of work attaches to its epic as a sub-issue. If no suitable epic exists, create one first.

---

## Issue Format

Issue templates live in `.github/ISSUE_TEMPLATE/`:

| Template | When to use |
|---|---|
| `Bug` | A wrong result, a crash, a failure under `jit` / `grad` / `vmap`, or a dtype or speed regression |
| `Feature` | One deliverable, such as a function, operator, module or strategy |
| `Design` | Settle one open question about an API, a contract, a dependency or a package boundary |
| `Refactor` | Change how the code is built without changing what it computes |
| `Chore` | Maintenance with no new behaviour, such as a dependency bump, CI, pins or a release |
| `Docs — fix` | An existing page, section or notebook that is wrong, out of date or unclear |
| `Docs — tutorial` | A new tutorial or notebook that teaches one idea end to end |
| `Research — survey` | Map an external library, paper or prior art onto this project |
| `Research — experiment` | Settle an open question by experiment |
| `Epic` | Issues that ship together, with the children as native sub-issues |

Each section carries a one-line hint. Delete a section the hint marks as optional when it does not apply. Every template ends with `## Related`, for issues that give context; parents, children and blockers are native links, not lists in the body.

---

## Creating issues

New issues should use one of the templates in `.github/ISSUE_TEMPLATE/` so that labels, required sections, and title conventions are consistent.

### From the UI

Click **New issue** on the repo's Issues tab and pick a template. The body is pre-filled with the section scaffolding — fill in, apply labels and milestone, submit.

### From the CLI

For drafted content, write the body to a file (minus the template's YAML frontmatter), then:

```bash
gh issue create \
  --title "feat(primitives): diagonal BLR update step" \
  --body-file /tmp/issue-body.md \
  --label "type:feature,area:algorithmic,layer:0-primitives,wave:1,priority:p1" \
  --milestone "v0.1-diagonal"
```

To open the UI in a browser with a template pre-selected:

```bash
gh issue create --web
```

The web flow opens `/issues/new/choose` so you can pick the template in the UI. `gh issue create` does not support pre-selecting a template for the web path; the `--template` flag is only used as starting body text in the non-web flow.

After the issue is created, apply native parent / blocked-by links via the `poe` tasks documented below in the Relationships section (or `uv run poe gh-sub` / `uv run poe gh-block`).

### From Claude Code

The maintainer's personal `report` skill writes the body, following these templates, and the `gh-issue` skill files it over REST and applies the native sub-issue and blocked-by links. The `link-gh-issues` skill in this repo applies links in bulk.

Example prompts:

- "Open a feature issue for the diagonal BLR update step, under epic #27"
- "File a design issue for the per-parameter prior question"
- "Open a research survey comparing pof with this project, based on my notes in `<path>`"

---

## Drafting a wave backlog

For large planning exercises (new wave, new release, large refactor), draft the whole backlog as one markdown file **before** opening GitHub issues. A template lives at [`docs/templates/wave-backlog.md`](https://github.com/jejjohnson/kernellib/blob/main/docs/templates/wave-backlog.md).

Why:

- **Review the whole wave in one scroll** instead of clicking through 15 half-drafted issues
- **Share context once** at the top (Shared Context · Design Snapshot · Intended Package Layout · Runtime Boundary) rather than duplicating across every child issue
- **Stable draft IDs** (`<PREFIX>-01`, `<PREFIX>-02`, …) let child issues reference each other before GitHub issue numbers exist

Workflow:

1. Copy `docs/templates/wave-backlog.md` into your project's `.plans/` directory (gitignored). Rename to describe the wave — e.g. `.plans/wave-1-backlog.md`.
2. Pick a short project prefix (e.g. `PYX` for pyrox, `OBX` for optax_bayes). Number drafts sequentially.
3. Fill in shared context at the top, then draft each issue body.
4. When the file is ready, open each draft as a real GitHub issue using the matching `.github/ISSUE_TEMPLATE/`. Copy the body verbatim.
5. Record GitHub issue numbers next to draft IDs in the backlog file, or replace draft IDs throughout. Update cross-references.
6. Either delete the backlog file or archive it in `.plans/archive/`.

---

## Relationships

Parents, children and blockers are GitHub's **native** links, applied after the issue is opened; the body does not repeat them as lists. The body keeps one block at the bottom, for issues that give context but are not part of the work:

```markdown
## Related
- #12 (the same pool, a different bug)
```

| Relationship | Native feature | REST endpoint |
|---|---|---|
| Parent / child | Sub-issues | `POST …/sub_issues` / `DELETE …/sub_issue` |
| Blocked by | Typed dependency | `POST …/dependencies/blocked_by` |
| Blocks | The same link, applied on the blocked issue | `POST …/dependencies/blocked_by` |
| Related | None | the `## Related` block |

#### From the UI

- **Sub-issues** — open the parent issue, side-panel → *Sub-issues* → *Create sub-issue* or *Add existing sub-issue*.
- **Blocked by** — open the blocked issue, side-panel → *Development* → *Mark as blocked by*.

#### From the CLI (`poe` tasks)

For scripted work, the repo ships a helper script wrapped by three `make` targets:

```bash
# Link children as sub-issues under a parent
uv run poe gh-sub 7 42 43 44

# Mark issue 44 as blocked by 43
uv run poe gh-block 44 43

# Inspect parent / sub-issues / blocking / blocked-by for an issue
uv run poe gh-show 44
```

Direct script usage (same functionality plus unlink commands):

```bash
bash .github/scripts/link-issues.sh sub     <parent> <child> [<child> ...]
bash .github/scripts/link-issues.sh block   <issue> <blocker>
bash .github/scripts/link-issues.sh unsub   <parent> <child>
bash .github/scripts/link-issues.sh unblock <issue> <blocker>
bash .github/scripts/link-issues.sh show    <issue>
```

The script calls the REST API, resolves issue numbers to the numeric issue ids the link endpoints take, and treats "already linked" as a no-op so re-runs are safe. Set `GH_REPO=owner/repo` to act on another repository.

#### From Claude Code

The `link-gh-issues` skill (at `.claude/skills/link-gh-issues/SKILL.md`) guides Claude through the same operations — useful for bulk-applying relationships from a drafted backlog, or checking an epic's sub-issues and blockers.

Example prompts:

- "Apply the relationships from epic #29"
- "Link #42, #43, #44 as sub-issues of #7"
- "Mark #44 as blocked by #43"
- "What's blocking #44?" (Claude runs `uv run poe gh-show 44`)

#### Raw REST calls (for reference)

Under the hood the helper runs these (both link endpoints take the issue's numeric `id`, not its number):

```bash
gh api repos/{owner}/{repo}/issues/<parent>/sub_issues -F sub_issue_id=<child id>
gh api repos/{owner}/{repo}/issues/<issue>/dependencies/blocked_by -F issue_id=<blocker id>
```

An issue's id comes from `gh api repos/{owner}/{repo}/issues/<N> --jq .id`. The script uses REST rather than GraphQL because GraphQL is blocked in Claude sessions.

---

## Pre-commit checklist

Run these locally before opening a PR:

```bash
uv run poe format       # ruff format . + ruff check --fix .   (applies changes)
uv run poe lint         # ruff check .                         (CI-style check)
uv run poe typecheck    # ty check
uv run poe test         # pytest
```

Note that `uv run poe format` **mutates files** — it formats and applies autofixes. `uv run poe lint` is the CI-parity read-only check. Run `uv run poe format` first, commit the result, then run `uv run poe lint` / `uv run poe test` to verify.

Pre-commit hooks run ruff on every commit. Run `uv run poe precommit` to apply them to all files manually.

Commit messages follow the [Conventional Commits](https://www.conventionalcommits.org/) specification — enforced on PR titles by `.github/workflows/conventional-commits.yml`.
