(function () {
  const detail = document.getElementById("task-detail");
  const warning = document.getElementById("task-refresh-message");
  if (detail.dataset.terminal === "true") return;
  const pageUrl = new URL(detail.dataset.statusUrl, window.location.href);
  if (detail.dataset.page) pageUrl.searchParams.set("page", detail.dataset.page);
  const summaryUrl = new URL(pageUrl);
  if (detail.dataset.page) summaryUrl.searchParams.set("summary", "1");
  const options = () => ({signal: AbortSignal.timeout?.(20000), cache: "no-store", headers: {Accept: "application/json"}, credentials: "same-origin"});
  let itemCounts = document.getElementById("task-item-counts").textContent;
  itemCounts = JSON.stringify(JSON.parse(itemCounts));
  function updateProgress(container, progress) {
    if (!container) return;
    container.hidden = !progress;
    if (!progress) return;
    const bar = container.querySelector("progress");
    bar.max = progress.total;
    bar.value = progress.completed;
    container.querySelector("[data-progress-count]").textContent =
      progress.completed + " / " + progress.total + " observations processed" +
      (progress.skipped ? " · " + progress.skipped + " skipped" : "");
    const phase = progress.phase;
    container.querySelector("[data-progress-phase]").textContent = phase
      ? phase.label + (phase.total ? " · " + phase.completed + " / " + phase.total : "") +
        (phase.estimate ? " · " + phase.estimate : "")
      : "";
  }
  function updateAnalysisProgress(container, progress) {
    if (!container) return;
    container.hidden = !progress;
    if (!progress) return;
    const bar = container.querySelector("progress");
    container.querySelector("[data-analysis-phase]").textContent = progress.label + (progress.total
      ? " · " + progress.completed + " / " + progress.total + " " + progress.unit + " completed" : "") +
      (progress.estimate ? " · " + progress.estimate : "");
    if (progress.total) {
      bar.max = progress.total;
      bar.value = progress.completed;
    } else {
      bar.removeAttribute("value");
      bar.removeAttribute("max");
    }
  }
  function updatePagination(pagination) {
    const nav = document.getElementById("task-item-navigation");
    if (!nav || !pagination) return;
    nav.hidden = pagination.pages < 2;
    nav.querySelector("[data-task-page-label]").textContent =
      "Page " + pagination.page + " of " + pagination.pages + " · " +
      pagination.first + "–" + pagination.last + " of " + pagination.count + " observations";
    const links = {
      first: pagination.page > 1 ? 1 : null,
      previous: pagination.page > 1 ? pagination.page - 1 : null,
      next: pagination.page < pagination.pages ? pagination.page + 1 : null,
      last: pagination.page < pagination.pages ? pagination.pages : null
    };
    for (const [direction, number] of Object.entries(links)) {
      const link = nav.querySelector('[data-task-page="' + direction + '"]');
      link.hidden = number === null;
      if (number !== null) link.href = "?page=" + number;
    }
  }

  async function refresh() {
    try {
      const response = await fetch(summaryUrl, options());
      if (!response.ok || response.redirected) throw new Error("Refresh failed");
      const data = await response.json();
      const status = document.getElementById("task-status");
      document.getElementById("task-heading").textContent = data.is_terminal ? "Result" : "Progress";
      document.getElementById("task-live").hidden = data.is_terminal;
      if (status.textContent !== data.status_label) status.textContent = data.status_label;
      status.dataset.status = data.status;
      const estimate = document.getElementById("task-estimate");
      estimate.hidden = !data.task_estimate;
      estimate.textContent = data.task_estimate || "";
      document.getElementById("task-message").textContent = data.message || "";
      document.getElementById("task-result-summary").textContent = data.result_summary === data.message ? "" : data.result_summary || "";
      updateProgress(detail.querySelector(".task-overview [data-observation-progress]"), data.observation_progress);
      const diagnostic = document.getElementById("diagnostic-failure");
      if (diagnostic && data.diagnostics) {
        for (const [stage, taskId] of Object.entries(data.diagnostics.task_ids)) {
          detail.querySelector('[data-task-id="' + stage + '"]').textContent = taskId || "—";
          detail.querySelector('[data-task-state="' + stage + '"]').textContent = data.diagnostics.task_states[stage] || "";
        }
        const seen = data.diagnostics.last_execution;
        document.getElementById("diagnostic-last-execution").textContent = seen
          ? "Last observed at " + seen.at + " · " + (seen.label || seen.state) + (seen.total ? " (" + seen.completed + "/" + seen.total + ")" : "")
          : "";
        const available = data.diagnostics.output_available;
        document.getElementById("diagnostic-output").textContent =
          available === undefined ? "" : (available ? "Worker output file found." : "Worker output file not found.");
        const manifest = document.getElementById("diagnostic-manifest");
        manifest.hidden = !data.diagnostics.manifest_url;
        if (data.diagnostics.manifest_url) manifest.href = data.diagnostics.manifest_url;
        if (data.status === "attention") diagnostic.closest("details").open = true;
        const failure = data.diagnostics.failure;
        if (failure) {
          diagnostic.closest("details").open = true;
          diagnostic.textContent = [failure.stage_label, failure.state, failure.error_type].filter(Boolean).join(" · ");
          if (!(data.message || "").includes(failure.reason)) diagnostic.textContent += ". " + failure.reason;
        }
      }
      for (const step of data.steps || []) {
        const row = detail.querySelector('[data-refresh-step="' + step.key + '"]');
        if (!row) continue;
        row.querySelector("[data-step-status]").textContent = step.status_label;
        updateProgress(row.querySelector("[data-observation-progress]"), step.observation_progress);
        updateAnalysisProgress(row.querySelector("[data-analysis-progress]"), step.analysis_progress);
        row.querySelector("[data-step-message]").textContent = step.message || "";
        const link = row.querySelector("[data-step-link]");
        link.hidden = !step.detail_url;
        if (step.detail_url) link.href = step.detail_url;
      }
      const retry = document.getElementById("embedding-retry");
      if (retry) retry.hidden = !data.retry_available;
      const download = document.getElementById("export-download");
      if (download) {
        document.getElementById("export-panel").hidden = !data.download_url;
        download.hidden = !data.download_url;
        if (data.download_url) download.href = data.download_url;
        const expiry = document.getElementById("export-expiry");
        expiry.hidden = !data.download_url || !data.expires_at;
        if (!expiry.hidden) {
          const date = new Date(data.expires_at);
          expiry.textContent = "Available until " + date.toLocaleString();
        }
      }
      const body = document.getElementById("task-items");
      const newCounts = JSON.stringify(data.counts);
      if (body && detail.dataset.page && (newCounts !== itemCounts || data.is_terminal)) {
        const pageResponse = await fetch(pageUrl, options());
        if (!pageResponse.ok || pageResponse.redirected) throw new Error("Page refresh failed");
        const page = await pageResponse.json();
        updatePagination(page.pagination);
        if (!body.contains(document.activeElement)) {
          body.replaceChildren();
          document.getElementById("observation-results").hidden = !page.items.length;
          page.items.forEach(function (item) {
            const row = document.createElement("tr");
            [item.observation_id || "—", item.mediafile_label || item.mediafile_id || "—", item.status_label || item.status, item.message || ""].forEach(function (value, index) {
              const cell = document.createElement("td");
              if (index === 1 && item.mediafile_url) {
                const link = document.createElement("a"); link.href = item.mediafile_url; link.textContent = value; cell.appendChild(link);
              } else cell.textContent = value;
              row.appendChild(cell);
            });
            body.appendChild(row);
          });
          itemCounts = JSON.stringify(page.counts);
        } else if (data.is_terminal) {
          window.setTimeout(refresh, 4000);
          return;
        }
      }
      warning.hidden = true;
      if (data.is_terminal) return;
    } catch (error) {
      if (warning.hidden) warning.textContent = "The task status could not be refreshed. Retrying shortly.";
      warning.hidden = false;
    }
    window.setTimeout(refresh, 4000);
  }
  window.setTimeout(refresh, 4000);
})();
