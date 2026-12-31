#!/usr/bin/env bash
# Keeps storage/ (SQLite DB, models, artifacts) between CI runs on an orphan branch "agentweather-data".
# The branch is rewritten as ONE commit every time, so the repository does not grow with every hourly run.
#   bash automation/data_branch.sh restore
#   bash automation/data_branch.sh save "message"
set -euo pipefail
BRANCH="${AGENTWEATHER_DATA_BRANCH:-agentweather-data}"
STORE="${AGENTWEATHER_STORAGE:-storage}"
cmd="${1:-}"

case "$cmd" in
  restore)
    if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
      git fetch --depth=1 origin "$BRANCH"
      rm -rf "$STORE"; mkdir -p "$STORE"
      git archive FETCH_HEAD | tar -x -C "$STORE"
      echo "restored $(find "$STORE" -type f | wc -l) files from $BRANCH"
    else
      mkdir -p "$STORE"
      echo "no data branch yet, starting empty"
    fi
    ;;
  save)
    msg="${2:-update data}"
    [ -d "$STORE" ] || { echo "nothing to save"; exit 0; }
    tmp="$(mktemp -d)"
    origin_url="$(git remote get-url origin)"
    auth_header="$(git config --local --get http.https://github.com/.extraheader || true)"   # set by actions/checkout
    cp -a "$STORE/." "$tmp/"
    rm -rf "$tmp/logs"                      # logs are rebuilt, no need to ship them
    cd "$tmp"
    git init -q -b "$BRANCH"
    git config user.name "agentweather-bot"
    git config user.email "agentweather-bot@users.noreply.github.com"
    git add -A
    git commit -q -m "$msg $(date -u +%FT%TZ)"
    git remote add origin "$origin_url"
    [ -n "$auth_header" ] && git config http.https://github.com/.extraheader "$auth_header"
    git push -q --force origin "$BRANCH"
    echo "saved to $BRANCH"
    ;;
  *) echo "usage: $0 restore|save [message]"; exit 2;;
esac
