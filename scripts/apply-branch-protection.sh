#!/usr/bin/env bash
#
# apply-branch-protection.sh — apply the recommended `master` protection for churn.
#
# Branch protection (and rulesets) require the repo to be PUBLIC or on GitHub Pro;
# on a private free repo the API returns HTTP 403. Run this the moment the repo is
# public or upgraded — it's idempotent (the classic-protection PUT replaces).
#
# Settings (standard for a Rust/Python OSS lib taking outside contributors):
#   - require a pull request before merging, with 1 approving review
#   - dismiss stale approvals when new commits are pushed
#   - require all conversations resolved before merging
#   - block force-pushes and deletions of master
#   - admins are NOT forced through review (enforce_admins=false) so the solo
#     maintainer can still merge their own PRs until there's a second reviewer
#   - required status checks: NONE yet (add CI check names here once CI lands — v1.2)
#
# Requires: gh authenticated with `repo` scope and admin on the repo.
# Usage:  scripts/apply-branch-protection.sh [owner/repo] [branch]

set -euo pipefail

REPO="${1:-pjdurden/churn}"
BRANCH="${2:-master}"

read -r -d '' BODY <<'JSON' || true
{
  "required_status_checks": null,
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "dismiss_stale_reviews": true,
    "require_code_owner_reviews": false,
    "required_approving_review_count": 1
  },
  "restrictions": null,
  "required_conversation_resolution": true,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON

echo "Applying branch protection to $REPO@$BRANCH ..."
if printf '%s' "$BODY" | gh api -X PUT "repos/$REPO/branches/$BRANCH/protection" \
      -H "Accept: application/vnd.github+json" --input - >/tmp/_bp_out 2>/tmp/_bp_err; then
  echo "Done. Current protection:"
  gh api "repos/$REPO/branches/$BRANCH/protection" \
    --jq '"  required approvals: \(.required_pull_request_reviews.required_approving_review_count)
  dismiss stale approvals: \(.required_pull_request_reviews.dismiss_stale_reviews)
  require conversation resolution: \(.required_conversation_resolution.enabled)
  enforce for admins: \(.enforce_admins.enabled)
  allow force pushes: \(.allow_force_pushes.enabled)
  allow deletions: \(.allow_deletions.enabled)"'
else
  echo "FAILED:" >&2
  cat /tmp/_bp_err >&2
  if grep -qi "Upgrade to GitHub Pro" /tmp/_bp_err; then
    echo >&2
    echo "Branch protection needs the repo to be PUBLIC or on GitHub Pro." >&2
    echo "  - make it public:  gh repo edit $REPO --visibility public --accept-visibility-change-consequences" >&2
    echo "  - or enable Pro in https://github.com/settings/billing, then re-run this script." >&2
  fi
  rm -f /tmp/_bp_out /tmp/_bp_err
  exit 1
fi
rm -f /tmp/_bp_out /tmp/_bp_err

echo
echo "Note: once CI exists (v1.2), require its checks by adding them to"
echo "required_status_checks in this script, e.g.:"
echo '  "required_status_checks": { "strict": true, "contexts": ["cargo-test", "clippy", "pytest"] }'
