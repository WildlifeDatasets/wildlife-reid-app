#!/bin/bash

# prepare django
# python manage.py makemigrations --noinput --verbosity 2
python manage.py migrate --noinput --verbosity 2 || exit $?

if [ "${CAID_SEED_DEV_USERS:-0}" = "1" ]; then
    python manage.py seed_dev_users || exit $?
fi

# Development sources are bind-mounted, so collect them at startup for nginx_dev.
# handyhelpers bundles css-b64-images test CSS referencing an absent fixture image.
python manage.py collectstatic --noinput --verbosity 1 --ignore '*css-b64-images*test*'

# start "local" celery worker
PGAPPNAME=api-celery C_FORCE_ROOT=false celery -A caidapp.celery_app worker --pool threads --concurrency 4 --loglevel info &

# Keep one interactive graph warm without occupying the general API worker.
PGAPPNAME=beta-review celery -A caidapp.celery_app worker --hostname=beta-review@%h --queues=beta_review --pool=threads --concurrency=1 --prefetch-multiplier=1 --loglevel=info &

# Run one scheduler for the API deployment; it dispatches tasks to the API worker.
PGAPPNAME=api-beat celery -A caidapp.celery_app beat --loglevel info --schedule /data/celerybeat-schedule --pidfile /tmp/caid-celerybeat.pid &

# start django

PGAPPNAME=api-web python manage.py runserver 0.0.0.0:22280

# this is not reloading the page when changes are made
# uvicorn CarnivoreIDApp.asgi:application \
#     --host 0.0.0.0 \
#     --port 8080 \
#     --log-level debug \
#     --reload
#     --log-config logging.yaml \
