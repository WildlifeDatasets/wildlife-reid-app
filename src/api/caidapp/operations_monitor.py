"""Sample operational metrics without loading Django or writing to PostgreSQL."""

import ast
import csv
import json
import logging
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

from celery import Celery
from psycopg2 import Error as PostgresError
from psycopg2 import connect

INTERVAL = 5
DAY = 86400
STORE = Path("/operations/samples.sqlite3")
LOGGER = logging.getLogger(__name__)
WORKGROUP_FIRST_ARG = {
    "caidapp.tasks.init_identification",
    "caidapp.tasks.prepare_duplicate_hashes",
    "caidapp.tasks.prepare_observation_embeddings",
    "caidapp.tasks.prepare_shared_identification",
    "caidapp.tasks.refresh_workgroup_identification_dashboard",
    "caidapp.tasks.run_identification_on_unidentified_for_workgroup_task",
    "caidapp.tasks.refresh_identities_suggestions_task",
    "caidapp.tasks.compute_identity_code_suggestions_task",
}
ARCHIVE_TASKS = {"prepare_taxon_archive", "predict_prepared_media"}


def cpu_times():
    """Read cumulative host CPU ticks and idle ticks from procfs."""
    with open("/proc/stat", encoding="ascii") as stat:
        ticks = [int(value) for value in stat.readline().split()[1:9]]
    return sum(ticks), sum(ticks[3:5])


def gpu_sample():
    """Read utilization and memory for each visible NVIDIA GPU."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if not rows or any(len(row) != 5 for row in rows):
        return None
    return [
        {
            "index": index,
            "name": name,
            "utilization": int(utilization) if utilization.isdecimal() else None,
            "memory_used": int(used) if used.isdecimal() else None,
            "memory_total": int(total) if total.isdecimal() else None,
        }
        for index, name, utilization, used, total in rows
    ]


def inspect_argument(value, expected_type):
    """Read Celery's bounded repr, which can be truncated for large tasks."""
    if not isinstance(value, str) or len(value) > 4096:
        return None
    try:
        result = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    return result if isinstance(result, expected_type) else None


def active_tasks(celery_app, broker):
    """Collect live worker replies and retain only task identifiers and scope."""
    broker.connect()
    replies = celery_app.control.inspect(timeout=1, connection=broker).active(safe=True)
    if not replies:
        return None

    tasks = []
    for worker, requests in replies.items():
        for request in requests:
            name = request["name"]
            kwargs = inspect_argument(request.get("kwargs"), dict) or {}
            group_id = kwargs.get("workgroup_id", kwargs.get("organization_id"))
            if group_id is None and name in WORKGROUP_FIRST_ARG:
                args = inspect_argument(request.get("args"), (list, tuple))
                if args:
                    group_id = args[0]
            started = request.get("time_start")
            tasks.append(
                {
                    "id": request["id"],
                    "name": name,
                    "worker": worker,
                    "queue": (request.get("delivery_info") or {}).get("routing_key"),
                    "started": started if isinstance(started, (int, float)) and started > 0 else None,
                    "workgroup_id": group_id if type(group_id) is int and group_id > 0 else None,
                    "workgroup": None,
                }
            )
    return {"workers": sorted(replies), "tasks": tasks}


def database_metrics(cursor):
    """Count client connections across databases and group them by source."""
    cursor.execute(
        "SELECT current_setting('max_connections')::int, current_setting('superuser_reserved_connections')::int"
    )
    limit, reserved = cursor.fetchone()
    cursor.execute(
        """
        SELECT COALESCE(NULLIF(application_name, ''), '—'), COALESCE(host(client_addr), 'local'),
               COALESCE(state, 'unknown'), count(*)::int
        FROM pg_stat_activity
        WHERE backend_type = 'client backend'
        GROUP BY 1, 2, 3
        ORDER BY 4 DESC, 1, 2, 3
    """
    )
    clients = cursor.fetchall()
    return {
        "used": sum(row[3] for row in clients),
        "limit": limit,
        "reserved": reserved,
        "clients": clients,
    }


def resolve_workgroups(cursor, tasks):
    """Enrich active tasks using recorded application runs and taxon archives."""
    missing = [task["id"] for task in tasks if task["workgroup_id"] is None]
    matches = {}
    if missing:
        cursor.execute(
            """
            SELECT run.workgroup_id, ids.task_id
            FROM caidapp_taskrun run
            CROSS JOIN LATERAL
                (VALUES (run.prepare_task_id), (run.compute_task_id), (run.store_task_id)) ids(task_id)
            WHERE ids.task_id = ANY(%s) AND run.workgroup_id IS NOT NULL
        """,
            (missing,),
        )
        matches.update((task_id, group_id) for group_id, task_id in cursor.fetchall())
    archive_tasks = [task["id"] for task in tasks if task["name"] in ARCHIVE_TASKS and task["id"] not in matches]
    if archive_tasks:
        cursor.execute(
            """
            SELECT archive.taxon_task_id, owner.workgroup_id
            FROM caidapp_uploadedarchive archive
            JOIN caidapp_caiduser owner ON owner.id = archive.owner_id
            WHERE archive.taxon_task_id = ANY(%s)
        """,
            (archive_tasks,),
        )
        matches.update(cursor.fetchall())
    for task in tasks:
        task["workgroup_id"] = task["workgroup_id"] or matches.get(task["id"])
    group_ids = sorted({task["workgroup_id"] for task in tasks if task["workgroup_id"] is not None})
    if group_ids:
        cursor.execute("SELECT id, name FROM caidapp_workgroup WHERE id = ANY(%s)", (group_ids,))
        names = dict(cursor.fetchall())
        for task in tasks:
            task["workgroup"] = names.get(task["workgroup_id"])


def connect_postgres():
    """Reserve one reused read-only PostgreSQL session for sampling."""
    connection = connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=2,
        application_name="operations-monitor",
        options="-c statement_timeout=1500 -c default_transaction_read_only=on",
    )
    connection.autocommit = True
    return connection


def open_store():
    """Open or initialize the collector's local SQLite database."""
    STORE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(STORE, timeout=1)
    with connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS samples (
                sampled_at INTEGER PRIMARY KEY,
                cpu_percent REAL,
                gpu_percent INTEGER,
                db_used INTEGER,
                payload TEXT NOT NULL
            )
        """
        )
    return connection


def sample_history(connection, cutoff):
    """Return hourly maxima and the client breakdown at each connection peak."""
    rows = connection.execute(
        """
        WITH ranked AS (
            SELECT sampled_at, sampled_at / 3600 * 3600 AS hour, cpu_percent, gpu_percent, db_used,
                   row_number() OVER (PARTITION BY sampled_at / 3600 ORDER BY db_used DESC, sampled_at) AS db_rank
            FROM samples WHERE sampled_at >= ?
        ), hours AS (
            SELECT hour, max(cpu_percent) AS cpu_peak, max(gpu_percent) AS gpu_peak, max(db_used) AS db_peak,
                   count(*) AS sample_count,
                   max(CASE WHEN db_rank = 1 AND db_used IS NOT NULL THEN sampled_at END) AS db_peak_at
            FROM ranked GROUP BY hour
        )
        SELECT hour, cpu_peak, gpu_peak, db_peak, sample_count, db_peak_at, samples.payload
        FROM hours LEFT JOIN samples ON samples.sampled_at = hours.db_peak_at
        ORDER BY hour DESC
        """,
        (cutoff,),
    )
    return [
        {
            "hour": hour,
            "cpu_peak": cpu,
            "gpu_peak": gpu,
            "db_peak": db_peak,
            "sample_count": count,
            "db_peak_at": peak_at,
            "db_clients": json.loads(payload)["database"]["clients"] if payload else [],
        }
        for hour, cpu, gpu, db_peak, count, peak_at, payload in rows
    ]


def read_samples(include_history=False):
    """Read recent samples for the admin dashboard without writing to disk."""
    result = {"latest": None}
    if include_history:
        result["history"] = []
    if not STORE.is_file():
        return result
    cutoff = int(time.time()) - 3 * DAY
    with closing(sqlite3.connect(f"{STORE.as_uri()}?mode=ro", uri=True, timeout=1)) as connection:
        row = connection.execute(
            "SELECT payload FROM samples WHERE sampled_at >= ? ORDER BY sampled_at DESC LIMIT 1", (cutoff,)
        ).fetchone()
        if row:
            result["latest"] = json.loads(row[0])
        if include_history:
            result["history"] = sample_history(connection, cutoff)
    return result


def record_sample(connection, sample, clean_up):
    """Persist the sample and delete expired rows when daily cleanup is due."""
    gpus = sample["gpus"] or []
    gpu_peak = max((gpu["utilization"] for gpu in gpus if gpu["utilization"] is not None), default=None)
    database = sample["database"]
    with connection:
        connection.execute(
            "INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?, ?)",
            (
                sample["sampled_at"],
                sample["cpu_percent"],
                gpu_peak,
                database["used"] if database else None,
                json.dumps(sample),
            ),
        )
        if clean_up:
            connection.execute("DELETE FROM samples WHERE sampled_at < ?", (sample["sampled_at"] - 3 * DAY,))


def main():
    """Run the sampler at five-second intervals."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("kombu").setLevel(logging.WARNING)
    celery_app = Celery("operations_monitor", broker=os.environ["RABBITMQ_URL"])
    broker = celery_app.connection_for_write(connect_timeout=1)
    store = open_store()
    postgres = None
    previous_cpu = cpu_times()
    last_cleanup_day = None
    last_group_lookup = 0
    cached_groups = {}
    high_since = None
    alerted = False
    retry_postgres_at = 0
    broker_available = True

    while True:
        tick = time.monotonic()
        sampled_at = int(time.time())
        cpu = cpu_times()
        elapsed_ticks = cpu[0] - previous_cpu[0]
        cpu_percent = round(100 * (1 - (cpu[1] - previous_cpu[1]) / elapsed_ticks), 1) if elapsed_ticks > 0 else None
        previous_cpu = cpu
        gpus = gpu_sample()
        try:
            celery_sample = active_tasks(celery_app, broker)
        except Exception as exc:
            broker.release()
            if broker_available:
                LOGGER.warning("Celery inspection failed (%s)", type(exc).__name__)
            celery_sample = None
        broker_available = celery_sample is not None
        database = None
        if tick >= retry_postgres_at:
            try:
                if postgres is None:
                    postgres = connect_postgres()
                with postgres.cursor() as cursor:
                    database = database_metrics(cursor)
                    tasks = celery_sample["tasks"] if celery_sample else []
                    active_keys = {(task["id"], task["name"]) for task in tasks}
                    if tasks and (tick - last_group_lookup >= 60 or active_keys != cached_groups.keys()):
                        try:
                            resolve_workgroups(cursor, tasks)
                        except PostgresError as exc:
                            LOGGER.warning("Workgroup lookup failed (%s)", exc.pgcode or type(exc).__name__)
                        cached_groups = {
                            (task["id"], task["name"]): (task["workgroup_id"], task["workgroup"]) for task in tasks
                        }
                        last_group_lookup = tick
                    for task in tasks:
                        key = (task["id"], task["name"])
                        if key in cached_groups:
                            task["workgroup_id"], task["workgroup"] = cached_groups[key]
            except PostgresError as exc:
                LOGGER.warning("PostgreSQL sampling failed (%s)", exc.pgcode or type(exc).__name__)
                if postgres is not None:
                    postgres.close()
                postgres = None
                retry_postgres_at = tick + 15
        if database and database["used"] >= 0.8 * (database["limit"] - database["reserved"]):
            high_since = tick if high_since is None else high_since
            if not alerted and tick - high_since >= 300:
                LOGGER.warning(
                    "PostgreSQL connection usage has exceeded 80%% for five minutes (%s/%s). Clients: %s",
                    database["used"],
                    database["limit"] - database["reserved"],
                    database["clients"],
                )
                alerted = True
        else:
            high_since = None
            if database is not None:
                alerted = False
        day = sampled_at // DAY
        record_sample(
            store,
            {
                "sampled_at": sampled_at,
                "cpu_percent": cpu_percent,
                "gpus": gpus,
                "database": database,
                "celery": celery_sample,
            },
            clean_up=day != last_cleanup_day,
        )
        last_cleanup_day = day
        time.sleep(max(0, INTERVAL - (time.monotonic() - tick)))


if __name__ == "__main__":
    main()
