(() => {
    const job = document.querySelector('[data-job-poll]');
    if (!job) return;
    const url = new URL(location.href);
    url.searchParams.set('format', 'json');
    const status = job.querySelector('.task-status');
    const message = document.getElementById('duplicate-job-message');
    const warning = document.getElementById('task-refresh-message');

    async function refresh() {
        if (!document.hidden && !job.contains(document.activeElement)) {
            try {
                const response = await fetch(url, {headers: {Accept: 'application/json'}, signal: AbortSignal.timeout?.(20000), cache: 'no-store'});
                if (!response.ok || response.redirected) throw new Error('Refresh failed');
                const data = await response.json();
                if (['succeeded', 'failed', 'cancelled'].includes(data.status) && !job.contains(document.activeElement)) {
                    location.reload();
                    return;
                }
                status.dataset.status = data.status;
                status.textContent = data.status === 'running' ? 'Processing' : 'Queued';
                if (message.textContent !== data.message) message.textContent = data.message;
                warning.hidden = true;
            } catch {
                if (warning.hidden) warning.textContent = 'The job status could not be refreshed. Retrying shortly.';
                warning.hidden = false;
            }
        }
        window.setTimeout(refresh, 3000);
    }
    window.setTimeout(refresh, 3000);
})();
