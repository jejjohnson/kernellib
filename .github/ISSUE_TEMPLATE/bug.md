---
name: Bug
about: A wrong result, a crash, a failure under jit / grad / vmap, or a dtype or speed regression.
title: "fix(<scope>): <what goes wrong>"
labels: ["type:bug"]
---

## Problem
<!-- What's wrong, and by how much? -->

## Reproduction
<!-- The smallest code that shows it. First line: where and when you ran it. -->
```python

```

## Expected Behavior
<!-- The right answer, and how you know it. -->

## Actual Behavior
<!-- What you get instead. -->
```text

```

## Suspected Cause
<!-- Where you think it goes wrong. Delete if unknown. -->

## Change
<!-- The files the fix touches. -->
-

## Numbers and API
<!-- Do results or public names change? -->
- Numbers:
- Public API:

## Environment
<!-- The versions that matter. -->
-

## Definition of Done
- [ ] A regression test reproduces the bug, and fails before the fix
- [ ] The fix lands, and the test is green
- [ ] `uv run poe check` is green

## Related
<!-- Issues for context only, with a few words on why. Sub-issues and blockers are native links, not lists here. -->
-
