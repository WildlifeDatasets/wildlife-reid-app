#!/usr/bin/env bash
# Deploy this checkout as the staging or prod environment.
#
#   ./deploy.sh staging            deploy origin/main
#   ./deploy.sh staging <ref>      deploy any branch, tag or commit to staging
#   ./deploy.sh prod v1.2.3        deploy a release tag to prod
#   ALLOW_UNTAGGED=1 ./deploy.sh prod <commit>   deploy a commit to prod (rollbacks)
#
# Each environment lives in its own checkout with its own .env (see docs/deployment.md).
# The script refuses to run when the .env belongs to the other environment.
set -euo pipefail

cd "$(dirname "$0")"

die() { echo "deploy: $*" >&2; exit 1; }
usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
env_value() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d "\"'"; }

ENV=${1:-}
REF=${2:-}
case "$ENV" in
  staging) REF=${REF:-origin/main} ;;
  prod) [[ -n "$REF" ]] || die "prod deploys need a release tag, e.g. ./deploy.sh prod v1.2.3" ;;
  *) usage ;;
esac

[[ -f .env ]] || die "no .env in $(pwd); copy deploy/env/$ENV.env.example and fill it in"
[[ "$(env_value CAID_ENV)" == "$ENV" ]] \
  || die "this checkout's .env has CAID_ENV='$(env_value CAID_ENV)', not '$ENV'"
# Separate image tags keep a staging build from replacing the images prod runs.
[[ "$(env_value TAG)" == ":$ENV" ]] || die ".env must set TAG=:$ENV"
[[ -n "$(env_value COMPOSE_PROJECT_NAME)" ]] || die ".env must set COMPOSE_PROJECT_NAME"

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  git status --short --untracked-files=no
  die "tracked files have local changes; commit or discard them first"
fi

echo "=== Deploy $ENV started at $(date '+%Y-%m-%d %H:%M:%S') ==="
git fetch --tags --prune origin
if [[ "$ENV" == prod && "${ALLOW_UNTAGGED:-0}" != 1 ]]; then
  git rev-parse -q --verify "refs/tags/$REF" >/dev/null \
    || die "tag '$REF' not found (to deploy a commit, e.g. for a rollback, set ALLOW_UNTAGGED=1)"
fi

PREVIOUS=$(git describe --tags --always HEAD)
git checkout --quiet --detach "$REF"
CURRENT=$(git describe --tags --always HEAD)
echo "Deploying $CURRENT (was $PREVIOUS)"

# Build while the old containers keep serving; only `up` causes a short restart.
docker compose build --pull

if [[ "$ENV" == prod && "${SKIP_PREDEPLOY_DUMP:-0}" != 1 ]]; then
  # The API applies migrations on start, so keep a dump from just before the switch.
  dump_dir="$HOME/caid-predeploy"
  mkdir -p "$dump_dir" && chmod 700 "$dump_dir"
  dump="$dump_dir/$(date +%Y%m%d-%H%M%S)-before-$CURRENT.sql.gz"
  echo "Dumping the database to $dump (set SKIP_PREDEPLOY_DUMP=1 to skip)"
  docker compose exec -T db sh -c 'pg_dump --no-owner --no-privileges -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
    | gzip -1 > "$dump.tmp"
  mv "$dump.tmp" "$dump"
  # Keep the two newest pre-deploy dumps.
  ls -1t "$dump_dir"/*.sql.gz | tail -n +3 | xargs -r rm --
fi

docker compose up -d --remove-orphans
docker compose ps

echo "$(date '+%Y-%m-%d %H:%M:%S') $ENV $PREVIOUS -> $CURRENT" >> .deploy-history.log
echo "=== Deploy $ENV finished at $(date '+%Y-%m-%d %H:%M:%S') ==="
if [[ "$ENV" == prod ]] && ! git rev-parse -q --verify "refs/tags/$PREVIOUS" >/dev/null; then
  echo "Roll back with: ALLOW_UNTAGGED=1 ./deploy.sh $ENV $PREVIOUS"
else
  echo "Roll back with: ./deploy.sh $ENV $PREVIOUS"
fi
