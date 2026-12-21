#!/usr/bin/env bash
# Set up the nightly CAID backup on the server. Safe to run again.
#
#   sudo deploy/backup/install.sh NAS_EXPORT
#   e.g. sudo deploy/backup/install.sh 147.228.125.60:/volume2/caid_backup
#
# Mounts the NAS share at /mnt/caid_backup (via /etc/fstab), installs restic, creates the
# restic repository and its password, and enables caid-backup.timer (daily at 03:00).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
nas_export=${1:-}
mount_point=/mnt/caid_backup
config_dir=/etc/caid-backup

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
[[ -n "$nas_export" ]] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

echo "== packages"
apt-get install -y restic nfs-common

echo "== NAS mount at $mount_point"
mkdir -p "$mount_point"
if ! grep -qE "^[^#]+[[:space:]]$mount_point[[:space:]]" /etc/fstab; then
  cp /etc/fstab "/etc/fstab.bak.$(date +%Y%m%d%H%M%S)"
  echo "$nas_export $mount_point nfs rw,_netdev,nofail,x-systemd.automount,x-systemd.mount-timeout=30 0 0" >> /etc/fstab
  systemctl daemon-reload
fi
ls "$mount_point" >/dev/null 2>&1 || true
mountpoint -q "$mount_point" || mount "$mount_point"
mountpoint -q "$mount_point" || { echo "could not mount $nas_export" >&2; exit 1; }
touch "$mount_point/.caid-write-test" && rm "$mount_point/.caid-write-test" \
  || { echo "root cannot write to the share; ask the NAS admin to map root (no root squash)" >&2; exit 1; }

echo "== config in $config_dir"
install -d -m 700 "$config_dir"
[[ -f "$config_dir/caid-backup.env" ]] \
  || install -m 600 "$here/caid-backup.env.example" "$config_dir/caid-backup.env"
if [[ ! -f "$config_dir/restic-password" ]]; then
  (umask 077; openssl rand -base64 32 > "$config_dir/restic-password")
  new_password=1
fi

echo "== scripts and timer"
install -m 755 "$here/caid-backup.sh" /usr/local/sbin/caid-backup
install -m 755 "$here/restore-db.sh" /usr/local/sbin/caid-restore-db
install -m 644 "$here/caid-backup.service" "$here/caid-backup.timer" /etc/systemd/system/

echo "== restic repository"
# shellcheck source=caid-backup.env.example
source "$config_dir/caid-backup.env"
export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE
if ! restic cat config >/dev/null 2>&1; then
  restic init
fi

systemctl daemon-reload
systemctl enable --now caid-backup.timer
systemctl list-timers caid-backup.timer --no-pager

if [[ -n "${new_password:-}" ]]; then
  cat <<EOF

A new restic password was created in $config_dir/restic-password.
Copy it somewhere outside this server now (e.g. your password manager):
without it the backups on the NAS cannot be read.

    sudo cat $config_dir/restic-password
EOF
fi
cat <<EOF

Run the first backup now and watch it:
    sudo systemctl start caid-backup && journalctl -u caid-backup -f
EOF
