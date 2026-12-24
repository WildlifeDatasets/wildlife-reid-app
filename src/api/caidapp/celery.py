import logging
import os
import threading
from datetime import timedelta

from celery import Celery, signals, states

RABBITMQ_URL = os.environ["RABBITMQ_URL"]
REDIS_URL = os.environ["REDIS_URL"]

# set the default Django settings module for the 'celery' program
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "CarnivoreIDApp.settings")

logger = logging.getLogger("app.celery")

app = Celery("caidapp", broker=RABBITMQ_URL, backend=REDIS_URL)
app.config_from_object("django.conf:settings", namespace="CELERY")

# update celery configuration
app.conf.task_routes = {
    # recognition workflow
    # TODO(remove-legacy-predict): Remove this disabled route with the cleanup in TODO.md.
    # "predict": {"queue": "taxon_worker"},
    "prepare_taxon_archive": {"queue": "taxon_worker"},
    "predict_prepared_media": {"queue": "taxon_worker"},
    "read_capture_times": {"queue": "duplicate_worker"},
    "reclassify_observations": {"queue": "taxon_worker"},
    "redetect_bboxes": {"queue": "taxon_worker"},
    # detection workflow
    "detect": {"queue": "detection_worker"},
    "detectionsimplelog": {"queue": "detection_worker"},
    # identification workflow
    "compute_observation_embeddings": {"queue": "identification_worker"},
    "train_identification": {"queue": "identification_worker"},
    "identify": {"queue": "identification_worker"},
    "detect_identification_outliers": {"queue": "identification_worker"},
    "detect_image_copies": {"queue": "identification_worker"},
    "detect_most_similar": {"queue": "identification_worker"},
}
app.conf.update(task_track_started=True)

# Beat publishes this task every three hours; the API worker performs the refresh.
app.conf.beat_schedule = {
    **(app.conf.beat_schedule or {}),
    "check-email-imports": {
        "task": "caidapp.tasks.check_email_imports",
        "schedule": timedelta(minutes=1),
        "options": {"queue": "celery", "expires": 60},
    },
    "maintain-model-weight-download": {
        "task": "caidapp.tasks.maintain_model_weight_download",
        "schedule": timedelta(minutes=1),
        "options": {"queue": "celery", "expires": 60},
    },
    "maintain-identification-refreshes": {
        "task": "caidapp.tasks.maintain_identification_refreshes",
        "schedule": timedelta(seconds=15),
        "options": {"queue": "celery", "expires": 15},
    },
    "maintain-exact-duplicate-hashes": {
        "task": "caidapp.tasks.maintain_duplicate_hashes",
        "schedule": timedelta(minutes=15),
        "options": {"queue": "celery", "expires": 15 * 60},
    },
    "cleanup-export-files-weekly": {
        "task": "caidapp.tasks.cleanup_export_files",
        "schedule": timedelta(days=7),
        "options": {"queue": "celery"},
    },
    "cleanup-embedding-run-files-weekly": {
        "task": "caidapp.tasks.cleanup_embedding_run_files",
        "schedule": timedelta(days=7),
        "options": {"queue": "celery"},
    },
    "refresh-identification-dashboard-every-three-hours": {
        "task": "caidapp.tasks.refresh_identification_dashboard_stats",
        "schedule": timedelta(hours=3),
        "options": {"queue": "celery", "expires": 3 * 60 * 60},
    },
}

# Staging restores prod data, including mailbox settings. Turn off polling there so it
# does not take emails that prod should import.
if os.getenv("CAID_EMAIL_IMPORT_ENABLED", "true").lower() in ("0", "false", "no", "off"):
    app.conf.beat_schedule.pop("check-email-imports", None)


def _signal_context(sender=None, task_id=None, task=None, args=None, kwargs=None, **extra):
    parts = [
        f"pid={os.getpid()}",
        f"thread={threading.get_ident()}",
    ]
    if sender is not None:
        parts.append(f"sender={getattr(sender, 'hostname', sender)}")
    if task_id:
        parts.append(f"task_id={task_id}")
    if task is not None:
        parts.append(f"task_name={getattr(task, 'name', task)}")
    if args is not None:
        parts.append(f"args_len={len(args)}")
    if kwargs is not None:
        parts.append(f"kwargs_keys={sorted(kwargs.keys())}")
    if extra:
        parts.extend(f"{key}={value!r}" for key, value in extra.items())
    return " ".join(parts)


@signals.worker_ready.connect
def _on_worker_ready(sender=None, **kwargs):
    logger.info("Celery worker ready: %s", _signal_context(sender=sender, **kwargs))
    if str(getattr(sender, "hostname", "")).startswith("beta-review@"):
        return
    # Warm missing or stale snapshots after a restart, without waiting for Beat.
    try:
        app.send_task(
            "caidapp.tasks.refresh_identification_dashboard_stats",
            kwargs={"due_only": True},
            queue="celery",
            expires=3 * 60 * 60,
        )
    except Exception:
        logger.exception("Could not enqueue initial identification dashboard refresh")


@signals.worker_shutdown.connect
def _on_worker_shutdown(sender=None, **kwargs):
    logger.info("Celery worker shutdown: %s", _signal_context(sender=sender, **kwargs))


@signals.task_received.connect
def _on_task_received(sender=None, request=None, **kwargs):
    logger.debug(
        "Celery task received: %s",
        _signal_context(
            sender=sender,
            task_id=getattr(request, "id", None),
            task=getattr(request, "task", None),
            args=getattr(request, "args", None),
            kwargs=getattr(request, "kwargs", None),
        ),
    )


@signals.task_prerun.connect
def _on_task_prerun(sender=None, task_id=None, task=None, args=None, kwargs=None, **extra):
    logger.debug(
        "Celery task prerun: %s", _signal_context(sender=sender, task_id=task_id, task=task, args=args, kwargs=kwargs)
    )


@signals.task_postrun.connect
def _on_task_postrun(sender=None, task_id=None, task=None, args=None, kwargs=None, retval=None, state=None, **extra):
    logger.log(
        logging.DEBUG if state == states.SUCCESS else logging.INFO,
        "Celery task postrun: %s state=%r retval_type=%s",
        _signal_context(sender=sender, task_id=task_id, task=task, args=args, kwargs=kwargs),
        state,
        type(retval).__name__ if retval is not None else None,
    )


@signals.task_failure.connect
def _on_task_failure(sender=None, task_id=None, exception=None, args=None, kwargs=None, einfo=None, **extra):
    logger.error(
        "Celery task failure: %s exception=%r traceback=%s",
        _signal_context(sender=sender, task_id=task_id, args=args, kwargs=kwargs),
        exception,
        getattr(einfo, "traceback", None),
    )


# load task modules
app.autodiscover_tasks(["caidapp"])
