document.addEventListener("DOMContentLoaded", async function pollIdentificationRefresh() {
    const indicator = document.getElementById("identification-refresh-progress");
    if (!indicator) return;
    const summary = document.getElementById("identity-refresh-summary");
    const warning = document.getElementById("identity-refresh-warning");
    let interval = 15000;
    try {
        const response = await fetch(indicator.dataset.progressUrl, {signal: AbortSignal.timeout?.(20000), cache: "no-store"});
        if (!response.ok) throw new Error("Could not load identification progress");
        const {refresh, identification_tasks} = await response.json();
        for (const [operation, status] of Object.entries(identification_tasks ?? {})) {
            const task = document.getElementById(`identification-${operation}-status`);
            if (task) task.hidden = status !== "Processing";
        }
        indicator.classList.toggle("d-none", !refresh);

        const controls = document.getElementById("identification-refresh-controls");
        if (controls) {
            controls.querySelector('[value="refresh"]').classList.toggle("d-none", !!refresh?.active);
            controls.querySelector('[value="stop_refresh"]').classList.toggle("d-none", !refresh?.active);
            controls.elements.run_uuid.value = refresh?.uuid || "";
        }

        if (!refresh && summary) summary.textContent = "";
        if (refresh) {
            interval = refresh.active ? 5000 : 15000;
            const parts = [refresh.step ? `Step ${refresh.step} of ${refresh.total_steps} · ${refresh.step_label}` : refresh.message];
            const phase = refresh.feature_progress || refresh.analysis_progress;
            const total = phase?.total;
            const hasCount = Number.isInteger(total) && total > 0 && Number.isInteger(phase?.completed);
            if (phase) {
                const percent = hasCount ? Math.floor(100 * phase.completed / total) : null;
                parts.push(hasCount
                    ? `${phase.label} (${percent}% · ${phase.completed.toLocaleString()} / ${total.toLocaleString()}${phase.unit ? ` ${phase.unit}` : ""})`
                    : phase.label);
                if (phase.estimate) parts.push(phase.estimate);
            } else if (refresh.feature_status === "finalizing") {
                parts.push("Saving results");
            } else if (refresh.feature_status === "attention") {
                parts.push("Status could not be confirmed");
            }
            if (refresh.task_estimate) parts.push(refresh.task_estimate);
            const description = parts.join(" · ");
            const step = refresh.step || 0;
            const fullCircle = ["succeeded", "partial"].includes(refresh.status);
            indicator.style.setProperty("--refresh-section", `${360 / refresh.total_steps}deg`);
            indicator.style.setProperty("--refresh-angle", `${fullCircle ? 360 : 360 * step / refresh.total_steps}deg`);
            indicator.firstElementChild.textContent = refresh.active
                ? `${step}/${refresh.total_steps}`
                : ({succeeded: "✓", cancelled: "■"}[refresh.status] || "!");
            const summaryText = `Suggestions ${refresh.active ? "updating" : "last updated"} · ${description}`;
            if (summary && summary.textContent !== summaryText) summary.textContent = summaryText;
            if (indicator.title !== description) {
                indicator.title = description;
            }
            const progressLabel = refresh.active ? `${step}/${refresh.total_steps} · ` : "";
            indicator.setAttribute("aria-label", progressLabel + "Refresh task details. " + description);
            indicator.href = indicator.dataset.taskListUrl + refresh.uuid + "/";
        }
        warning.hidden = true;
    } catch {
        if (warning.hidden) {
            warning.textContent = "Identification progress may be out of date. Retrying automatically.";
            warning.hidden = false;
        }
    }
    setTimeout(pollIdentificationRefresh, interval);
});
