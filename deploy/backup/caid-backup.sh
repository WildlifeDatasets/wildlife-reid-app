#!/usr/bin/env bash
# Nightly backup of the CAID databases, small Docker volumes and server config into a
# restic repository on the NAS. Media files are not included: they live on the NAS already.
#
# Installed as /usr/local/sbin/caid-backup and run by caid-backup.timer as root.
# Settings: /etc/caid-backup/caid-backup.env (see caid-backup.env.example).
set -euo pipefail

CONFIG=${CAID_BACKUP_CONFIG:-/etc/caid-backup/caid-backup.env}
# shellcheck source=caid-backup.env.example
source "$CONFIG"

: "${RESTIC_REPOSITORY:?set RESTIC_REPOSITORY in $CONFIG}"
: "${RESTIC_PASSWORD_FILE:?set RESTIC_PASSWORD_FILE in $CONFIG}"
: "${BACKUP_MOUNT:?set BACKUP_MOUNT in $CONFIG}"
: "${PROJECTS:?set PROJECTS in $CONFIG}"
export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE
SPOOL_DIR=${SPOOL_DIR:-/var/backups/caid}
KEEP_DAILY=${KEEP_DAILY:-5}
VOLUMES=${VOLUMES:-"private-data api-data"}
SERVER_PATHS=${SERVER_PATHS:-"/etc/nginx/sites-available /etc/fstab"}

ping_monitor() {
  [[ -n "${HEALTHCHECK_URL:-}" ]] || return 0
  curl -fsS -m 10 --retry 3 -o /dev/null "${HEALTHCHECK_URL}$1" || true
}
trap 'rc=$?; if (( rc != 0 )); then echo "backup FAILED (exit $rc)" >&2; ping_monitor /fail; fi; exit $rc' EXIT
ping_monitor /start

# Without the NAS mounted, restic would write into the empty local mount point.
# Listing the directory first wakes an automount.
ls "$BACKUP_MOUNT" >/dev/null 2>&1 || true
mountpoint -q "$BACKUP_MOUNT" || { echo "$BACKUP_MOUNT is not mounted" >&2; exit 1; }

volume_root="$(docker info --format '{{.DockerRootDir}}')/volumes"
install -d -m 700 "$SPOOL_DIR"

for project in $PROJECTS; do
  echo "== $project"
  db=$(docker ps -q --filter "label=com.docker.compose.project=$project" \
                    --filter "label=com.docker.compose.service=db")
  [[ -n "$db" ]] || { echo "no running db container for project $project" >&2; exit 1; }

  # A plain-text dump lets restic store only what changed since yesterday and compress it.
  dir="$SPOOL_DIR/$project"
  install -d -m 700 "$dir"
  docker exec "$db" sh -c 'pg_dump --no-owner --no-privileges -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
    > "$dir/db.sql.tmp"
  tail -c 300 "$dir/db.sql.tmp" | grep -q 'PostgreSQL database dump complete' \
    || { echo "database dump for $project is incomplete" >&2; exit 1; }
  mv "$dir/db.sql.tmp" "$dir/db.sql"
  echo "database dump: $(du -h "$dir/db.sql" | cut -f1)"

  paths=("$dir/db.sql")
  for volume in $VOLUMES; do
    data="$volume_root/${project}_${volume}/_data"
    if [[ -d "$data" ]]; then paths+=("$data"); else echo "warning: volume ${project}_${volume} not found"; fi
  done
  # The checkout's .env holds this environment's secrets and settings.
  workdir=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project.working_dir" }}' "$db")
  [[ -f "$workdir/.env" ]] && paths+=("$workdir/.env")

  restic backup --quiet --tag "$project" "${paths[@]}"
done

echo "== server config"
server_paths=()
for path in $SERVER_PATHS; do [[ -e "$path" ]] && server_paths+=("$path"); done
if (( ${#server_paths[@]} )); then restic backup --quiet --tag server "${server_paths[@]}"; fi

echo "== retention: keep $KEEP_DAILY daily snapshots per project"
restic forget --quiet --group-by host,tags --keep-daily "$KEEP_DAILY" --prune
restic check --quiet
restic snapshots --compact

ping_monitor ""
echo "backup finished"
