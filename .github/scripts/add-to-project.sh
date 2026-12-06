#!/usr/bin/env bash
# Add an issue to a GitHub Project (v2) and set its single-select fields.
#
# Used by .github/workflows/add-to-project.yml on every new issue; it also
# runs locally, with a token that has the `project` scope:
#
#   OWNER=jejjohnson NUMBER=13 ISSUE_ID=<issue node id> \
#     FIELDS="Initiative=functax Layer=Core" bash .github/scripts/add-to-project.sh
#
# FIELDS is a space-separated list of Field=Option pairs. A pair with an
# empty option is skipped. An option the project does not have is skipped
# with a warning, so a new repository never fails the run; add the option
# in the project's field settings and re-run.
#
# Adding an issue that is already in the project is a no-op that returns the
# existing item, so re-runs are safe.
set -euo pipefail

: "${OWNER:?OWNER is the login that owns the project}"
: "${NUMBER:?NUMBER is the project number}"
: "${ISSUE_ID:?ISSUE_ID is the issue node id}"
FIELDS="${FIELDS:-}"

warn() { echo "::warning::$*" >&2; }

project=$(gh api graphql -F owner="$OWNER" -F number="$NUMBER" -f query='
  query($owner: String!, $number: Int!) {
    repositoryOwner(login: $owner) {
      ... on ProjectV2Owner {
        projectV2(number: $number) {
          id
          fields(first: 50) {
            nodes { ... on ProjectV2SingleSelectField { id name options { id name } } }
          }
        }
      }
    }
  }' --jq '.data.repositoryOwner.projectV2')

project_id=$(jq -r '.id' <<<"$project")

item_id=$(gh api graphql -f project="$project_id" -f content="$ISSUE_ID" -f query='
  mutation($project: ID!, $content: ID!) {
    addProjectV2ItemById(input: {projectId: $project, contentId: $content}) { item { id } }
  }' --jq '.data.addProjectV2ItemById.item.id')
echo "Added to project ${OWNER}/${NUMBER} as item ${item_id}"

for pair in $FIELDS; do
  field="${pair%%=*}"
  value="${pair#*=}"
  [ -n "$value" ] || continue
  field_id=$(jq -r --arg f "$field" '.fields.nodes[] | select(.name == $f) | .id' <<<"$project")
  option_id=$(jq -r --arg f "$field" --arg v "$value" \
    '.fields.nodes[] | select(.name == $f) | .options[] | select(.name == $v) | .id' <<<"$project")
  if [ -z "$field_id" ]; then
    warn "The project has no single-select field named ${field}; skipped"
    continue
  fi
  if [ -z "$option_id" ]; then
    warn "The field ${field} has no option ${value}; skipped (add it in the project settings)"
    continue
  fi
  gh api graphql -f project="$project_id" -f item="$item_id" -f field="$field_id" \
    -f option="$option_id" -f query='
    mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
      updateProjectV2ItemFieldValue(input: {
        projectId: $project, itemId: $item, fieldId: $field,
        value: {singleSelectOptionId: $option}
      }) { projectV2Item { id } }
    }' >/dev/null
  echo "Set ${field} = ${value}"
done
