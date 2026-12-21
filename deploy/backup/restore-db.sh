#!/usr/bin/env bash
# Restore a database dump from the restic backups into a running Compose project.
#
#   caid-restore-db TARGET [SOURCE] [SNAPSHOT]
#
#   TARGET    project to restore into, e.g. carnivoreid-app-staging
#   SOURCE    project the dump came from (default: carnivoreid-app, i.e. prod)
#   SNAPSHOT  restic snapshot ID (default: latest snapshot of SOURCE)
#
# Typical use: refresh staging from last night's prod backup, which also tests the backup.
# Restoring into prod replaces its database and needs --force-prod.
# Installed as /usr/local/sbin/caid-restore-db; run as root.
set -euo pipefail

CONFIG=${CAID_BACKUP_CONFIG:-/etc/caid-backup/caid-backup.env}
# shellcheck source=caid-backup.env.example
source "$CONFIG"
export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE
SPOOL_DIR=${SPOOL_DIR:-/var/backups/caid}
PROD_PROJECT=${PROD_PROJECT:-carnivoreid-app}

die() { echo "restore: $*" >&2; exit 1; }

force_prod=0
args=()
for arg in "$@"; do
  if [[ "$arg" == --force-prod ]]; then force_prod=1; else args+=("$arg"); fi
done
set -- "${args[@]}"
target=${1:-}
source_project=${2:-$PROD_PROJECT}
snapshot=${3:-latest}
[[ -n "$target" ]] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
if [[ "$target" == "$PROD_PROJECT" && $force_prod != 1 ]]; then
  die "restoring into prod replaces its database; add --force-prod if that is what you want"
fi

project_filter="label=com.docker.compose.project=$target"
db=$(docker ps -q --filter "$project_filter" --filter "label=com.docker.compose.service=db")
[[ -n "$db" ]] || die "no running db container for project $target"

dump_path="$SPOOL_DIR/$source_project/db.sql"
restic snapshots --tag "$source_project" --path "$dump_path" "$snapshot" >/dev/null \
  || die "no snapshot '$snapshot' of $source_project contains $dump_path"
restic snapshots --compact --tag "$source_project" "$snapshot"

read -r -p "This replaces the database of '$target'. Type the project name to continue: " answer
[[ "$answer" == "$target" ]] || die "cancelled"

# Stop everything but the database so nothing writes during the restore.
mapfile -t others < <(docker ps -q --filter "$project_filter" | grep -v "^${db:0:12}")
if (( ${#others[@]} )); then
  echo "Stopping ${#others[@]} other containers of $target"
  docker stop "${others[@]}" >/dev/null
fi
restart_others() {
  if (( ${#others[@]} )); then docker start "${others[@]}" >/dev/null; fi
}
trap restart_others EXIT

docker exec "$db" sh -c '
  psql -v ON_ERROR_STOP=1 -q -U "$POSTGRES_USER" -d postgres \
    -c "DROP DATABASE IF EXISTS \"$POSTGRES_DB\" WITH (FORCE)" \
    -c "CREATE DATABASE \"$POSTGRES_DB\""'
echo "Loading the dump (this takes a while)"
restic dump --tag "$source_project" "$snapshot" "$dump_path" \
  | docker exec -i "$db" sh -c 'psql -v ON_ERROR_STOP=1 -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" >/dev/null'

echo "Database of $target restored from $source_project ($snapshot); restarting its other containers."
