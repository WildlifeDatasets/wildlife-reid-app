(() => {
    const monitor = document.getElementById("operations-monitor");
    const status = document.getElementById("operations-status");
    const percent = (value) => value == null ? "—" : `${value}%`;
    const localTime = (seconds) => new Date(seconds * 1000).toLocaleString();
    let historyAt = 0;

    function renderRows(id, rows, columns, emptyMessage) {
        const body = document.getElementById(id);
        body.replaceChildren();
        if (!rows.length) {
            const cell = body.insertRow().insertCell();
            cell.colSpan = columns;
            cell.textContent = emptyMessage;
            return;
        }
        for (const values of rows) {
            const row = body.insertRow();
            for (const value of values) {
                row.insertCell().append(value instanceof Node ? value : String(value ?? "—"));
            }
        }
    }

    function connectionPeak(hour) {
        if (hour.db_peak == null) {
            return null;
        }
        const details = document.createElement("details");
        details.dataset.hour = hour.hour;
        const summary = document.createElement("summary");
        summary.textContent = `${hour.db_peak} at ${localTime(hour.db_peak_at)}`;
        const clients = document.createElement("ul");
        for (const [application, address, state, count] of hour.db_clients) {
            const client = document.createElement("li");
            client.textContent = `${count} · ${application} · ${address} · ${state}`;
            clients.append(client);
        }
        details.append(summary, clients);
        return details;
    }

    function renderSample(sample) {
        const now = Math.floor(Date.now() / 1000);
        const stale = now - sample.sampled_at > 20;
        status.textContent = stale
            ? `Collector stopped updating. Last sample: ${localTime(sample.sampled_at)}`
            : `Last sample: ${localTime(sample.sampled_at)}`;
        document.getElementById("operations-cpu").textContent = percent(sample.cpu_percent);
        const db = sample.database;
        document.getElementById("operations-db").textContent = db
            ? `${db.used} / ${db.limit} (${db.reserved} reserved for superusers)`
                + (db.used >= 0.8 * (db.limit - db.reserved) ? " · High usage" : "")
            : "PostgreSQL unavailable";
        renderRows("operations-clients", db?.clients ?? [], 4, "No database sample.");
        const gpus = sample.gpus ?? [];
        renderRows("operations-gpus", gpus.map((gpu) => [
            `${gpu.index} · ${gpu.name}`,
            percent(gpu.utilization),
            gpu.memory_used == null || gpu.memory_total == null
                ? "—" : `${gpu.memory_used} / ${gpu.memory_total} MiB`,
        ]), 3, "GPU data unavailable.");

        const celery = sample.celery;
        document.getElementById("operations-workers").textContent = celery
            ? `Responding workers (${celery.workers.length}): ${celery.workers.join(", ")}`
            : "No workers replied to Celery inspection.";
        renderRows("operations-tasks", (celery?.tasks ?? []).map((task) => [
            `${task.name} · ${task.id}`,
            task.workgroup ?? (task.workgroup_id ? `#${task.workgroup_id}` : "—"),
            task.worker,
            task.queue,
            task.started == null ? "—" : `${Math.max(0, Math.round(sample.sampled_at - task.started))} s`,
        ]), 5, celery ? "No running tasks reported." : "Task data unavailable.");
    }

    async function refresh() {
        const url = new URL(monitor.dataset.source, window.location.href);
        const includeHistory = Date.now() >= historyAt;
        if (includeHistory) {
            url.searchParams.set("history", "1");
        }
        try {
            const response = await fetch(url, {cache: "no-store", signal: AbortSignal.timeout(8000)});
            if (!response.ok || response.redirected) {
                throw new Error("Monitoring endpoint unavailable");
            }
            const data = await response.json();
            if (data.latest) {
                renderSample(data.latest);
            } else {
                status.textContent = "Waiting for the first sample.";
            }
            if (includeHistory) {
                const history = document.getElementById("operations-history");
                const openHours = new Set(
                    Array.from(history.querySelectorAll("details[open]"), (details) => details.dataset.hour)
                );
                renderRows("operations-history", data.history.map((hour) => [
                    localTime(hour.hour), percent(hour.cpu_peak), percent(hour.gpu_peak),
                    connectionPeak(hour), hour.sample_count,
                ]), 5, "No history yet.");
                history.querySelectorAll("details").forEach((details) => {
                    details.open = openHours.has(details.dataset.hour);
                });
                historyAt = Date.now() + 60000;
            }
        } catch {
            status.textContent = "Could not refresh monitoring data.";
        } finally {
            setTimeout(refresh, 5000);
        }
    }

    refresh();
})();
