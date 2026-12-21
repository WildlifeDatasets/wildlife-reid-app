# Wildlife-ReID-App

## Run Application
The application is orchestrated using `docker-compose` - a tool for defining and running multi-container Docker application.

Before starting the application create `.env` file with secret variables.
```bash
echo "HF_TOKEN=..." >> .env  # Hugging Face token for SAM3
echo "ALLAUTH_GOOGLE_CLIENT_ID=..." >> .env
echo "ALLAUTH_GOOGLE_CLIENT_SECRET=..." >> .env
echo "CAID_HOST=147.228..." >> .env
```

The taxon worker uses the public [SpeciesNet crop classifier](https://github.com/google/cameratrapai)
(v4.0.3a). Rebuild the worker and deploy the API worker with it. The model
download task or first classification populates `/shared_data/models/weights/kagglehub`
from Kaggle and GitHub. No W&B account or private classifier artifact is required.
The existing MegaDetector and SAM3 pipeline still supplies the bounding boxes.

Each detection is classified separately on the prepared image or video frame.
The worker keeps the raw top prediction and score. For an animal prediction
below 65%, it sums probabilities across all related labels, checking genus,
family and order in that order. The first rank to reach 65% supplies the final
taxon and its combined confidence. For example, 40% for *Lynx lynx* and 30%
for *Lynx rufus* give 70% for *Lynx* if no other labels support that genus.
A family label contributes to its family and order only. Blank, vehicle and
human scores stay outside these sums, and remaining scores are not rescaled.

If no rank qualifies, the worker uses the detector category and confidence
(e.g. Animalia). Blank or unknown top predictions also use the detector.
Empty detections leave the no-detection placeholder untouched. The legacy
media CSV and categorized ZIP use the first detection as the media file summary.

SAM3 requires access to the gated model [facebook/sam3](https://huggingface.co/facebook/sam3):

1. Log in to Hugging Face with the account that owns `HF_TOKEN`.
2. Open the model page, complete the access form and accept its conditions.
   If the request requires approval, wait until access is granted.
3. Give the token permission to read the model. For a fine-grained token, enable
   **Read contents of gated repos you can access** and save the token permissions.

A token alone does not grant model access: the account must also complete the
model's access process. Otherwise, downloading `sam3.pt` fails with HTTP 403
(`you are not in the authorized list`), including when MegaDetector triggers the
SAM3 fallback during bbox suggestions.

If you only granted model access or changed permissions on the existing token,
click **Suggest BBox** again. Failed proposals are not reused, and the worker
retries downloading the missing weights. No container restart is needed when
the same token is already present in the worker. The first successful attempt
needs time to download and load SAM3; if the page stops waiting, click again
later to retrieve the pending/completed proposal.

If you changed the token value in `.env`, recreate the taxon worker so it receives
the new value (a simple restart does not reload environment variables):

```bash
docker compose up -d --force-recreate taxon_worker
```

The development service is `taxon_worker_dev`.
If access is denied, interactive bbox suggestions report the error and leave
observations unchanged. MegaDetector-only redetection remains available from the
bulk redetection confirmation page; it still applies the selected confidence threshold.

```bash
export CAID_HOST="147.228..."
```

```bash
docker compose up --build -d
```

or restart existing containers:
```bash
date && docker compose down && git pull && docker compose up -d --build && date
```


Production static assets are collected once during the API image build and served
by WhiteNoise through nginx. Restarts do not run `collectstatic` or read static
assets from the SSHFS volume. After changing static assets, rebuild and recreate
the API container (`./local.sh --default api` on a running local stack). Deploy the updated
`src/nginx/nginx.conf` together with the image; if nginx is already running,
restart it (`docker compose restart nginx`) to load the new static route.
Development still collects bind-mounted assets at startup for `nginx_dev`.

## Advanced setup

### Compose project name

Set project name (default is dir name) to shorten container name and distinguish between development and production.
```bash
echo "COMPOSE_PROJECT_NAME=caid_local" >> .env
```

## Production health status check


To check whether the application is running, you can use the following command to check the health status of the containers:
    1) Create account `system_healthcheck` and add ZIP files with mediafiles with various species (in taxon processing), 
        known identities (re-id database), and unknown identities (re-id query).
    2) Check manually the health status of the containers:
         ```bash
         docker compose exec api python manage.py healthcheck_inference
         ```
    3) Create `cron` job to check the health status of the containers every 4 hours:
         ```bash
         sudo touch /var/log/caid_healthcheck.log
         sudo chmod 664 /var/log/caid_healthcheck.log
         sudo crontab -e
         0 */4 * * * docker compose -f /home/myuser/Projects/CarnivoreID-App/docker-compose.yml exec api python manage.py healthcheck_inference >> /var/log/caid_healthcheck.log 2>&1
         ```


## Identification dashboard statistics

The API startup scripts launch Celery Beat alongside the API worker. The schedule
is defined in `src/api/caidapp/celery.py` under `app.conf.beat_schedule`: every
three hours it publishes `caidapp.tasks.refresh_identification_dashboard_stats`
to the `celery` queue. This task dispatches one refresh per workgroup to the API
worker. Failed refreshes retry independently up to three times; existing snapshots
remain available. When the worker starts, it also queues a refresh of missing or
stale snapshots without waiting for the first periodic run.

The dashboard displays the snapshot timestamp; running task status and action
availability still use current data. A workgroup without a snapshot is calculated
once on its first dashboard request if the worker has not prepared it yet.

After deploying, apply migrations and restart the API to start Beat and the worker.
Run only one Beat instance for the deployment. Its schedule state is persisted in
`/data/celerybeat-schedule`. If launching the API without the startup scripts,
start `celery -A caidapp.celery_app beat` alongside the API Celery worker.

The management command remains available for a manual, immediate refresh
(optionally limited to one workgroup):

```bash
docker compose exec api python manage.py refresh_identification_dashboard_stats --workgroup-id 1
```

## Email photo import

Set `EMAIL_IMPORT_ENCRYPTION_KEY` in the API and API worker environment before saving a Gmail app password.
Generate the key once with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`
and keep it with the other deployment secrets. Apply the Django migrations.

In **Workgroup Settings → Email photo import**, a workgroup administrator can enable one receiving Gmail
mailbox and enter its app password. Enter a sender's full address to filter incoming messages or leave it blank
to accept any sender. For example,
`Dec 11 2026 10:05:11, podyji1` matches the default subject template
`{datetime:MMM D YYYY H:mm:ss}, {locality}` and uses the application time zone. Use the template test in email
import settings to preview sample subjects. Values captured as `{taxon}` or `{identity}` are stored as source metadata.
A new locality name creates a workgroup locality without coordinates. An ambiguous name leaves the photo's
locality empty so it can be assigned later.

Celery checks the Gmail inbox every minute. The first check starts with matching messages already in the inbox.
Each message must contain one image. Its sender and plain-text body are saved as a note. Photos go into the
workgroup's monthly upload by capture date and each photo is queued for classification immediately. The settings page shows
the latest check and the most recent rejected message.

If Gmail IMAP certificate verification fails, check whether the API container's network uses TLS inspection.
If the inspection is intentional, obtain its trusted root CA certificate in PEM format from the network
administrator. Make it readable inside the API container, for example at `/private_data/mail-proxy-ca.pem`, set
`EMAIL_IMPORT_CA_FILE=/private_data/mail-proxy-ca.pem` in the deployment environment, and recreate the API container.
For Gmail IMAP, the importer trusts this CA alongside the system CAs and verifies the server hostname.

## Build `wrid-mlbase` image

```bash
docker build -t mjirik/wrid-mlbase:23.05 -f Dockerfile.wrid-mlbase .
```


### Development
On a machine without an NVIDIA GPU, build and start the CPU stack:

```bash
docker compose -f docker-compose.dev.yml -f docker-compose.dev.cpu.yml up -d --build
```

Open the [local app](http://localhost:13680/). The CPU workers use native
PyTorch CPU wheels, MegaDetector v1000 Cedar for animal detection, and the original SAM
model for identification masks. Species classification uses the public SpeciesNet
v4.0.3a crop model. Its weights download on first use and are shared across
worker restarts.

Cedar uses a 640-pixel inference size and a default detection confidence of 0.30.
Set `TAXON_MEGADETECTOR_MODEL=redwood` or `TAXON_MEGADETECTOR_MODEL=v5a` in
`.env` and recreate the taxon worker to use Redwood at 1280 pixels or v5a at 640 pixels.

For development with an NVIDIA GPU, use the standard stack:
```bash
docker compose -f docker-compose.dev.yml up -d --build
```

This also starts `duplicate_worker_dev`, a CPU-only process using the taxon worker
image and the shared media volume. It consumes only the duplicate queue; no extra
Compose file or GPU is required. Its health check verifies that Celery responds.

#### Local changes

After pulling changes, update the local development stack:

```bash
git pull
./local.sh --cpu                   # CPU development stack
./local.sh                         # NVIDIA development stack
```

The script uses Python 3 and remembers each stack's last successful update. It rebuilds images
when their Dockerfiles or dependency inputs change, restarts affected background
processes after bind-mounted source changes, and checks for pending database
migrations before starting the API. It also picks up uncommitted source edits.
The first run establishes a baseline by building the three images with Docker's
existing cache. Subsequent runs reuse unchanged images. An existing Compose
project for this checkout is reused automatically. Use `--project-name` to select
a particular project if you have multiple stacks.

To explicitly rebuild a single image and refresh its consumers, use:

```bash
./local.sh api                    # API and operations monitor
./local.sh taxon_worker           # taxon and CPU duplicate workers
./local.sh identification_worker # identification worker only
```

For the CPU stack, add `--cpu` before the service name (for example,
`./local.sh --cpu taxon_worker`).

Changes to `src/wildlife_model_cache.py` trigger both worker image builds.
If you run `docker-compose.yml` locally, use `./local.sh --default` after a pull.
That stack copies code into its images, so source changes trigger a rebuild too.
When starting just the CPU duplicate worker on a fresh machine,
build the taxon image first (`docker compose -f docker-compose.dev.yml build taxon_worker_dev`
for development).

Run the following command to view the resolved development configuration.
```bash
docker compose -f docker-compose.dev.yml config
```

#### Local sign-in

After migrations, the development stack creates `dev-admin` (Django superuser)
and `dev-user` (regular user). Both receive a personal workgroup and use the
default password `admin`. Sign in on the local [password sign-in page](http://localhost:13680/caidapp/djangologin/).

To choose passwords before the accounts are created, set `CAID_DEV_ADMIN_PASSWORD`
and `CAID_DEV_USER_PASSWORD` in `.env`. Startup preserves existing accounts, so
use `python manage.py changepassword dev-admin` inside `api_dev` to change a
password afterward. Set `CAID_SEED_DEV_USERS=0` in `.env` to skip automatic setup.

The API applies pending migrations automatically at startup. With `DEBUG=True`,
Django's development server also applies them before serving requests after
each reload. Adding a file in `caidapp/migrations` triggers a reload. If a
migration fails, check the API logs and fix the error before restarting.

After changing models, generate and review the migration files yourself.
The running development server can apply them as soon as they appear.

```bash
docker compose -f docker-compose.dev.yml exec api_dev python manage.py makemigrations
```


## Build initial ML docker image

```bash
docker build -t mjirik/wrid-mlbase:23.05 -f Dockerfile.wrid-mlbase . 
```


### Run tests

```bash 
docker compose -f docker-compose.dev.yml exec api_dev python manage.py test
```

Run the default fast subset and exclude tests tagged as `long`:

```bash
docker compose -f docker-compose.dev.yml exec api_dev python manage.py test_fast
```

Run only long Django tests:

```bash
docker compose -f docker-compose.dev.yml exec api_dev python manage.py test --tag=long
```

Run the normal Django suite but exclude long tests explicitly:

```bash
docker compose -f docker-compose.dev.yml exec api_dev python manage.py test --exclude-tag=long
```

### New upload smoke test

The new upload entry is shown to users who can use taxon classification, re-identification, or who have admin access.
Inside the form:

- users with only taxon classification upload directly to taxon processing,
- users with only re-id upload directly to re-identification,
- users with both choose between taxon processing and re-id,
- only users with base-dataset permission can mark a re-id upload as identified individuals for the base dataset.

To run the real new-upload integration healthcheck in development, mount your local test dataset into the dev containers:

```bash
echo "WRAP_TEST_DATA_HOST_DIR=C:/Users/mjirik/syno_bmc_home/my_bc_data/data/biology/orig/CarnivoreID" >> .env
```

Then rebuild the dev stack and run:

```bash
docker compose -f docker-compose.dev.yml exec api_dev python manage.py healthcheck_new_upload
```

This command uploads `2021-05-06_Tri_lokality_XYZ.zip` through the new upload endpoint, waits for async processing,
and verifies that a new locality `Xandovice` is created for the dedicated healthcheck user.
Unlike `manage.py test`, this is a live smoke check against the running development stack and its normal dev database.

### Sample data

The sample data can be added by creating `ArchiveCollection` with name `sample_data` and selection of several 
`UploadedArchive` instances into this collection.


## Observation filters and missing bounding boxes

The Observations filters distinguish **BBox of this observation** from counts in
the **containing media file**. Object-observation counts include objects without
a bbox and exclude no-detection placeholders. Bbox counts include complete,
positive-size normalized boxes. Both counts use all observations in the media
file, independently of other filters. The old multiple-observations checkbox is
replaced by these explicit counts.

To fill missing geometry, filter **BBox of this observation = No**, select the
observations (or all matching observations across pages), then choose
**Actions → Fill missing bboxes…**. Choose Auto (MegaDetector with SAM3 fallback),
MegaDetector, or SAM3 on the confirmation page. Each image media file is detected
once; videos are skipped until frame/time coordinates are supported.

Existing bboxes and unselected observations are preserved. A sole object
observation without a bbox receives a sole new detection automatically, keeping
its ID, identity, taxon and other annotations. Detections overlapping existing
bboxes are reserved for those existing objects. Multiple possible assignments
require manual review, even when the number of detections equals the number of
observations. The results link to the media-file detail: click **Suggest BBox**
on the appropriate observation, choose a saved detection and save the form.
Retained proposals are reused only while the source and annotations are unchanged.

Selected no-detection placeholders are reused for the first detection; additional
detections create observations without taxa or identities. **Sequences → Fill
missing bboxes…** also supports media files with no observations, creating
observations from detections or a no-detection placeholder when no animal is found.
Files changed during detection are skipped, and detector errors leave annotations
unchanged. This action uses the existing bbox worker and job table; no additional
database migration is required.

## Interactive β-Stability review

In **Observations**, select at least two observations. To review a full filtered
dataset, select a row and then **Select all matching**.

- **Annotate pairs · β-Stability** uses the authors’ standard algorithm. Two
  observations open a direct manual comparison without requiring embeddings.
- **Actions → β-Stability for large selections** uses the same review engine
  with bounded score sampling, blockwise nearest neighbors and a final check
  for unresolved weak links. The proposed groups and questions can differ.
- **My β-Stability reviews** reopens background reviews for 30 days after
  submission or the last update. Reselecting the observations after expiry
  rebuilds the graph from current inputs and the reviewer's saved judgments.

Videos, no-detection placeholders and unfinished uploads are excluded. The app
uses the newest shared, current embedding profile. If necessary, generate
embeddings and return to the review to check again. Each answer updates the
graph in the background. **Review last answer** corrects the latest decision.
The engine may request another answer about a contested pair. Proposed groups
and answers can be downloaded as CSV. Identity assignments stay unchanged.

Rebuild the API image and run migrations when upgrading. The API startup scripts
launch one dedicated Celery consumer for the `beta_review` queue. See the
[implementation assessment and benchmark](docs/beta-review.md) for sizing,
restart behavior and limitations.

# License

This project uses Annotorious (https://recogito.github.io/annotorious/),
licensed under the BSD 3-Clause License.
