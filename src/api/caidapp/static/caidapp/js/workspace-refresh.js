(() => {
    let current = document.querySelector('[data-workspace-refresh]');
    if (!current) return;

    const notice = document.getElementById('task-refresh-message');
    const hasInteraction = () => current.contains(document.activeElement)
        || !!current.querySelector('input[type="checkbox"]:checked, details[open]')
        || !!document.querySelector('.modal.show, dialog[open]');

    async function refresh() {
        if (!document.hidden && !hasInteraction()) {
            try {
                const response = await fetch(current.dataset.refreshUrl || window.location.href, {headers: {Accept: 'text/html'}, signal: AbortSignal.timeout?.(20000), cache: 'no-store'});
                if (!response.ok || response.redirected) throw new Error('Refresh failed');
                const html = new DOMParser().parseFromString(await response.text(), 'text/html');
                const next = html.getElementById(current.id);
                if (!next) throw new Error('Refresh failed');
                if (!hasInteraction()) {
                    current.replaceWith(next);
                    current = next;
                    document.dispatchEvent(new Event('workspace:refreshed'));
                }
                notice.hidden = true;
            } catch {
                if (notice.hidden) notice.textContent = current.dataset.refreshError;
                notice.hidden = false;
            }
        }
        if (current.dataset.workspaceRefresh) {
            window.setTimeout(refresh, Number(current.dataset.workspaceRefresh));
        }
    }

    window.setTimeout(refresh, Number(current.dataset.workspaceRefresh));
})();
