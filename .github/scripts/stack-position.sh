#!/usr/bin/env bash
# Decide whether a workflow run gets the full suite, from where the pull
# request sits in a stack. Writes `full=true|false` to $GITHUB_OUTPUT.
#
#   bottom (targets the default branch)  full
#   top (no open PR stacked on it)       full
#   middle                               fast gates only
#
# A push to main, a schedule or a manual run (workflow_dispatch) is always
# full, so a middle layer can be tested on demand:
#   gh workflow run ci.yml --ref <branch>
#
# Locally: EVENT=pull_request REPO=owner/name BASE=<base> HEAD_REF=<head> \
#   DEFAULT=main GITHUB_OUTPUT=/dev/stdout bash .github/scripts/stack-position.sh
set -euo pipefail

: "${EVENT:?EVENT is the event name}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is the step output file}"

if [ "$EVENT" != "pull_request" ]; then
  full=true
  reason="a ${EVENT} run is always full"
elif [ "${BASE:?}" = "${DEFAULT:?}" ]; then
  full=true
  reason="the PR targets ${DEFAULT}"
else
  children=$(gh api "repos/${REPO:?}/pulls?state=open&base=${HEAD_REF:?}" --jq length)
  if [ "$children" = "0" ]; then
    full=true
    reason="the PR is the top of its stack"
  else
    full=false
    reason="the PR is in the middle of its stack (open PRs stacked on it: ${children}); fast gates only"
  fi
fi

echo "full=${full}" >>"$GITHUB_OUTPUT"
echo "::notice::Full suite: ${full}, because ${reason}"
