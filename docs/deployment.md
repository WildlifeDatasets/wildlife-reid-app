# Deployment: prod, staging and backups

The server (147.228.43.21, Ubuntu 24.04, two GPUs) runs two copies of the app from one
`docker-compose.yml`:

| | prod | staging |
|---|---|---|
| URL | https://caid.kky.zcu.cz | https://caid-staging.kky.zcu.cz |
| Checkout | `~/Projects/CarnivoreID-App` | `~/Projects/CarnivoreID-App-staging` |
| Compose project | `carnivoreid-app` | `carnivoreid-app-staging` |
| Port (host nginx → app) | 13580 | 13581 |
| Deploys | release tags `v*` | `origin/main` or any ref |
| Media (SSHFS on NAS) | `/home/caid_shared_data` | `/home/caid_shared_data_staging` |
| Backed up | daily, 5 days kept | no (refreshed from prod backups) |

Each checkout has its own `.env` (templates in `deploy/env/`). Because each environment has
its own Compose project name, it gets its own containers, volumes, networks, broker and
database. `TAG=:prod` / `TAG=:staging` keeps their images apart.

The host nginx terminates HTTPS (certbot) and proxies each domain to its port.

## Deploying

```bash
cd ~/Projects/CarnivoreID-App-staging && ./deploy.sh staging          # origin/main
cd ~/Projects/CarnivoreID-App-staging && ./deploy.sh staging my-branch
cd ~/Projects/CarnivoreID-App && ./deploy.sh prod v1.2.3
```

`deploy.sh`:

1. Checks that the checkout's `.env` belongs to the environment you named.
2. Refuses to run if tracked files have local changes.
3. Checks out the ref (detached HEAD).
4. Builds the images while the old containers keep serving.
5. On prod only: dumps the database to `~/caid-predeploy/`, keeping the two newest dumps.
   The API runs migrations on start, so this is the rollback point for the data.
6. Runs `docker compose up -d`.

It prints the rollback command at the end and appends to `.deploy-history.log`.

A normal flow: merge to `main` → `./deploy.sh staging` → check staging → tag `vX.Y.Z` →
`./deploy.sh prod vX.Y.Z`.

## Backups

`deploy/backup/` holds a restic backup that runs every night at 03:00 (systemd timer):

- **Database:** a plain `pg_dump` of each project in `PROJECTS` (prod by default), written to
  `/var/backups/caid/<project>/db.sql`. The latest dump stays there as a quick local copy.
- **Volumes:** `private-data` and `api-data`.
- **Config:** the checkout's `.env`, plus `/etc/nginx/sites-available` and `/etc/fstab`.
- **Not included:** media files, which are on the NAS's RAID. Model caches can be
  downloaded again.

Snapshots go to `/mnt/caid_backup/restic` on the NAS. restic encrypts them and stores only
what changed since the last run. After every run, `restic forget --keep-daily 5 --prune`
removes older snapshots, and `restic check` verifies the repository.

### Install (once)

1. Ask the NAS admin for an NFS share, e.g. `147.228.125.60:/volume2/caid_backup`:
   - exported read/write to 147.228.43.21 only;
   - with root mapped to an account that can write (Synology: "Squash: Map root to admin"
     or "No mapping").
2. On the server:
   ```bash
   cd ~/Projects/CarnivoreID-App
   sudo deploy/backup/install.sh 147.228.125.60:/volume2/caid_backup
   ```
3. **Copy the restic password** (`sudo cat /etc/caid-backup/restic-password`) into a
   password manager. Without it the backups cannot be read.
4. Optional, but recommended: create a check on healthchecks.io (free) and put its URL in
   `HEALTHCHECK_URL` in `/etc/caid-backup/caid-backup.env`. You then get an email when a
   backup fails or does not run.
5. Run the first backup and watch it:
   ```bash
   sudo systemctl start caid-backup && journalctl -u caid-backup -f
   ```

### Everyday commands

```bash
systemctl list-timers caid-backup.timer          # next and last run
journalctl -u caid-backup --since yesterday      # log of the last run
sudo bash -c 'source /etc/caid-backup/caid-backup.env; export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE; restic snapshots'
```

### Restore

Database into staging. This is also the way to refresh staging, and it tests the backup:

```bash
sudo caid-restore-db carnivoreid-app-staging              # latest prod snapshot
sudo caid-restore-db carnivoreid-app-staging carnivoreid-app 1a2b3c4d
```

Database into prod, after data loss:

```bash
sudo caid-restore-db carnivoreid-app --force-prod
```

The script:

1. stops the project's other containers;
2. drops and recreates the database;
3. loads the dump;
4. starts the other containers again.

It asks you to type the project name before it drops anything.

A volume or the `.env`, with restic directly:

```bash
sudo bash -c 'source /etc/caid-backup/caid-backup.env; export RESTIC_REPOSITORY RESTIC_PASSWORD_FILE;
  restic restore latest --tag carnivoreid-app --target /tmp/caid-restore \
    --include /var/lib/docker/volumes/carnivoreid-app_private-data'
```

## Setting up staging (once)

1. **DNS:** ask the kky.zcu.cz DNS admin for `caid-staging.kky.zcu.cz` → 147.228.43.21.
   Hostnames cannot contain `_`, so `caid_staging` would not work.
2. **Media folder:** create the staging media folder on the NAS, next to prod's:
   ```bash
   ssh CaIDApp@147.228.43.25 mkdir -p /home/caid_shared_data_staging
   ```
3. **Checkout and `.env`:**
   ```bash
   cd ~/Projects
   git clone <repo-url> CarnivoreID-App-staging
   cd CarnivoreID-App-staging
   cp deploy/env/staging.env.example .env && chmod 600 .env
   ```
   Fill in the secrets with new values:
   - `DJANGO_SECRET_KEY`: `python3 -c "import secrets; print(secrets.token_urlsafe(50))"`
   - `EMAIL_IMPORT_ENCRYPTION_KEY`: a Fernet key, from
     `docker run --rm api:prod python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`
   - Copy `SFTP_PASSWORD`, `HF_TOKEN` and `SENTRY_DSN` from prod's `.env`.
   - For Google sign-in, add the staging redirect URI to the OAuth client.

   Keep `CAID_EMAIL_IMPORT_ENABLED=false`: staging's database is a copy of prod's, and it
   must not take emails from the mailboxes prod imports from.
4. **First deploy:** `./deploy.sh staging`, then
   `sudo caid-restore-db carnivoreid-app-staging` to load prod data.
   The images live only in prod's media folder, so staging shows records without their
   images unless you copy some media files into the staging folder.
5. **nginx and HTTPS:**
   ```bash
   sudo cp deploy/nginx/caid-staging.kky.zcu.cz.conf /etc/nginx/sites-available/caid-staging.kky.zcu.cz
   sudo ln -s /etc/nginx/sites-available/caid-staging.kky.zcu.cz /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d caid-staging.kky.zcu.cz
   ```

## Moving prod to this setup (once)

Prod already runs from `~/Projects/CarnivoreID-App` as project `carnivoreid-app`, so its
volumes stay as they are.

1. Add the new keys to its `.env` (see `deploy/env/prod.env.example`). The existing values
   stay.
   ```
   CAID_ENV=prod
   TAG=:prod
   HTTP_BIND=0.0.0.0
   HTTP_PORT=13580
   CAID_HOST=caid.kky.zcu.cz
   ```
2. Deploy a tag: `./deploy.sh prod vX.Y.Z`. If no release is tagged yet, deploy a commit
   instead: `ALLOW_UNTAGGED=1 ./deploy.sh prod <commit>`. Container names change from
   `carnivoreid-app-api` to `carnivoreid-app-api-1` and so on.
3. Close the direct port. Today port 13580 is open to the internet and bypasses HTTPS:
   1. In `/etc/nginx/sites-available/caid.kky.zcu.cz`, change `proxy_pass` to
      `http://127.0.0.1:13580`, then run `sudo nginx -t && sudo systemctl reload nginx`.
   2. Set `HTTP_BIND=127.0.0.1` in prod's `.env`.
   3. Run `docker compose up -d nginx`.
