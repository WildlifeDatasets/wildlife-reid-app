"""Update a local Compose stack using fingerprints of its build and runtime inputs."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

GROUPS = {
    "api": ("api", "operations_monitor"),
    "taxon_worker": ("taxon_worker", "duplicate_worker"),
    "identification_worker": ("identification_worker",),
}
UP = ("up", "-d", "--no-build", "--pull", "missing")


def capture(*command):
    """Read command output without exposing the resolved Compose environment."""
    return subprocess.check_output(command, text=True).strip()


def digest(value):
    """Hash stable JSON data without persisting its contents."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(*paths):
    """Hash current tracked and non-ignored untracked inputs, including local edits and deletions."""
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths]
    )
    result = hashlib.sha256()
    for name in sorted(set(names.split(b"\0")) - {b""}):
        path = Path(os.fsdecode(name))
        result.update(name + b"\0")
        if path.is_symlink():
            result.update(b"link\0" + os.fsencode(os.readlink(path)))
        elif path.is_file():
            result.update(b"file\0" + str(path.stat().st_mode & 0o111).encode())
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    result.update(block)
        else:
            result.update(b"missing")
        result.update(b"\0")
    return result.hexdigest()


def image_id(image):
    """Return the ID of an existing local image, or None if it is missing."""
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_paths(group, mode):
    """Distinguish image inputs from bind-mounted development sources."""
    source = f"src/{group}"
    paths = [".dockerignore"]
    if mode == "default":
        paths.append(source)
    else:
        paths.extend((f"{source}/Dockerfile*", f"{source}/requirements*"))
        if group == "api":
            paths.append(f"{source}/start_dev.sh")
        elif group == "identification_worker":
            paths.extend((f"{source}/sam3-best-mask.patch", f"{source}/wildlife-tools/pyproject.toml"))
        if mode == "cpu" and group != "api":
            paths.append("Dockerfile.workers-cpu")
    if group != "api":
        paths.append("src/wildlife_model_cache.py")
    return paths


def select_project(compose, suffix, explicit):
    """Reuse a single existing stack for this checkout, unless a project was specified."""
    config = json.loads(capture(*compose, "config", "--format", "json"))
    project = config["name"]
    if explicit or os.environ.get("COMPOSE_PROJECT_NAME") or project != Path.cwd().name:
        return compose, config
    projects = set(
        capture(
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label=com.docker.compose.project.working_dir={Path.cwd()}",
            "--filter",
            f"label=com.docker.compose.service=api{suffix}",
            "--format",
            '{{.Label "com.docker.compose.project"}}',
        ).splitlines()
    )
    if project in projects or not projects:
        return compose, config
    if len(projects) > 1:
        raise SystemExit("Multiple local Compose projects found. Select one with --project-name.")
    project = projects.pop()
    compose.extend(("--project-name", project))
    return compose, json.loads(capture(*compose, "config", "--format", "json"))


def wait_for(compose, *command):
    """Wait for a local service to respond before recording a successful update."""
    for _ in range(60):
        result = subprocess.run([*compose, *command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            return
        time.sleep(2)
    raise SystemExit(f"Service did not become ready: {command[2]}. Check Docker Compose logs.")


def update(compose, config, mode, suffix, requested, state_path):
    """Build affected images, migrate the local database and restart affected consumers."""
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    services = config["services"]
    selected = (requested,) if requested else tuple(GROUPS)
    updated = dict(state)
    recreate = set()
    for group in selected:
        service = group + suffix
        consumers = [name + suffix for name in GROUPS[group]]
        definition = services[service]
        image = definition["image"]
        build = digest(
            [fingerprint(*build_paths(group, mode)), definition.get("build"), image, definition.get("platform")]
        )
        runtime = digest([fingerprint(f"src/{group}"), [services[name] for name in consumers]])
        previous = state.get(group, {})
        current_id = image_id(image)
        if requested or not current_id or previous.get("build") != build or previous.get("image") != current_id:
            print(f"Building {service}", flush=True)
            subprocess.run([*compose, "build", service], check=True)
            current_id = image_id(image)
            if not current_id:
                raise SystemExit(f"Build did not produce image {image}.")
            recreate.update(consumers)
        elif previous.get("runtime") != runtime:
            print(f"Refreshing {service} source changes", flush=True)
            recreate.update(consumers)
        updated[group] = {"build": build, "runtime": runtime, "image": current_id}

    api = "api" + suffix
    nginx = "nginx" + suffix
    database = "django_db_dev" if suffix else "db"
    if not requested or requested == "api":
        subprocess.run([*compose, *UP, database, "broker" + suffix, "redis" + suffix], check=True)
        wait_for(compose, "exec", "-T", database, "pg_isready", "-h", "127.0.0.1", "-q")
        migrate = [*compose, "run", "--rm", "--no-deps", "--pull", "never", "-T", api, "python", "manage.py", "migrate"]
        print("Checking for pending database migrations", flush=True)
        if subprocess.run([*migrate, "--check"]).returncode != 0:
            subprocess.run([*migrate, "--noinput"], check=True)
            recreate.update(name + suffix for name in GROUPS["api"])

    if not requested:
        nginx_runtime = digest([fingerprint("src/nginx"), services[nginx]])
        if state.get("nginx") != nginx_runtime or api in recreate:
            recreate.add(nginx)
        updated["nginx"] = nginx_runtime

    if recreate:
        print("Refreshing " + ", ".join(sorted(recreate)), flush=True)
        subprocess.run([*compose, *UP, "--no-deps", "--force-recreate", *sorted(recreate)], check=True)
    if not requested:
        subprocess.run([*compose, *UP, "--wait", "--wait-timeout", "180"], check=True)
    if requested == "api" and capture(*compose, "ps", "-q", nginx):
        # Nginx resolves the backend address when it starts; reload after API recreation.
        subprocess.run([*compose, "restart", nginx], check=True)
    if not requested or requested == "api":
        port = 22280 if suffix else 8080
        # Check through Nginx on a full update so a stale upstream cannot pass the smoke check.
        host = nginx if not requested else "127.0.0.1"
        wait_for(
            compose,
            "exec",
            "-T",
            api,
            "python",
            "-c",
            "from urllib.request import Request, urlopen; "
            f"urlopen(Request('http://{host}:{port}/', headers={{'Host': 'localhost'}}), timeout=5).close()",
        )
    temporary = state_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(updated, indent=2) + "\n")
    temporary.replace(state_path)
    print("Local stack updated.", flush=True)


def main():
    """Run the selected local Compose profile without pulling Git changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--cpu", action="store_const", const="cpu", dest="mode")
    profile.add_argument("--default", action="store_const", const="default", dest="mode")
    parser.set_defaults(mode="dev")
    parser.add_argument("--project-name", "-p")
    parser.add_argument("service", choices=GROUPS, nargs="?")
    args = parser.parse_args()
    mode = args.mode
    suffix = "" if mode == "default" else "_dev"
    compose = ["docker", "compose", "-f", "docker-compose.yml" if mode == "default" else "docker-compose.dev.yml"]
    if mode == "cpu":
        compose.extend(("-f", "docker-compose.dev.cpu.yml"))
    if args.project_name:
        compose.extend(("--project-name", args.project_name))
    compose, config = select_project(compose, suffix, args.project_name)
    project = config["name"]
    folder = Path(".codex_tmp/local-deployment")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Updating Compose project {project} ({mode})", flush=True)
    with (folder / f"{project}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        update(compose, config, mode, suffix, args.service, folder / f"{project}-{mode}.json")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
