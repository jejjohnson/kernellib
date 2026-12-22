---
name: hide-bot-comments
description: Resolve the threads of addressed review comments on a kernellib pull request, then hide the Copilot and Codex comments in them as resolved. Use after fixing the automated reviewers' comments on a pull request.
---

# Hide addressed bot comments

This applies **only** to the GitHub Copilot and ChatGPT Codex bots (authors `copilot-pull-request-reviewer` and `chatgpt-codex-connector`). Human reviewers' comments are never hidden.

Address bot comments with code changes; **do not reply to them**. Once a bot comment is addressed (or deliberately declined; say why in the PR description or to the maintainer, not in a reply), resolve its thread, then hide the comment as resolved:

```bash
# 3a. Review-thread comment IDs (paginated: --paginate follows endCursor)
gh api graphql --paginate -f query='
  query($owner: String!, $repo: String!, $pr: Int!, $endCursor: String) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100, after: $endCursor) {
          pageInfo { hasNextPage endCursor }
          nodes { isResolved comments(first: 50) { nodes { id isMinimized author { login } } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 3b. Plain PR comment IDs (paginated: PRs can carry more than 100 comments)
gh api graphql --paginate -f query='
  query($owner: String!, $repo: String!, $pr: Int!, $endCursor: String) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        comments(first: 100, after: $endCursor) {
          pageInfo { hasNextPage endCursor }
          nodes { id isMinimized author { login } body }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 4. Hide an addressed bot comment as resolved
gh api graphql -f query='mutation($id: ID!) { minimizeComment(input: {subjectId: $id, classifier: RESOLVED}) { minimizedComment { isMinimized } } }' -f id=COMMENT_ID
```

- **Review-thread comments:** hide the bot's comments in resolved threads only.
- **Plain PR comments:** on stacked PRs, Codex posts its review as one plain comment ("💡 Codex Review") rather than as threads. Address every finding in it, then hide the bot comment.
- Skip comments that are already minimized.

GraphQL is refused in Claude's cloud sessions: there, resolve the threads with the GitHub tools the session offers and leave the hiding to a session that has GraphQL.
