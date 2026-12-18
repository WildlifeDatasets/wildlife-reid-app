function checkStatuses(fetchUrl, list = null) {
    const progressElements = list
        ? list.querySelectorAll('[data-archive-id]')
        : document.querySelectorAll('.upload-progress[data-archive-id]');
    const archiveIds = Array.from(progressElements).map(element => element.dataset.archiveId);
    if (!archiveIds.length) return;

    const requestUrl = new URL(fetchUrl, window.location.href);
    requestUrl.searchParams.set('ids', archiveIds.join(','));
    const rows = new Map(Array.from(progressElements, element => [Number(element.dataset.archiveId), element]));
    fetch(requestUrl, {cache: 'no-store'})
        .then(response => {
            if (!response.ok) throw new Error('Upload status request failed');
            return response.json();
        })
        .then(data => {
            data.archives.forEach(item => {
                const statusElement = document.getElementById('status-' + item.id);
                const statusText = statusElement?.querySelector('.badge-status-text');
                if (statusElement && statusText && statusText.textContent !== item.status) {
                    statusText.textContent = item.status;
                    Array.from(statusElement.classList)
                        .filter(className => className.startsWith('bg-'))
                        .forEach(className => statusElement.classList.remove(className));
                    statusElement.classList.add('bg-' + item.status_style);
                }
                if (statusElement && (statusElement.getAttribute('data-bs-original-title')
                    || statusElement.title) !== item.status_message) {
                    updateTooltip(statusElement, item.status_message);
                }

                if (list) {
                    const row = rows.get(item.id);
                    if (row) updateLiveUploadProgress(row, item);
                    return;
                }

                const progressElement = document.getElementById('progress-' + item.id);
                if (!progressElement) {
                    return;
                }
                if (!item.progress) {
                    progressElement.classList.add('d-none');
                    progressElement.removeAttribute('aria-valuenow');
                    progressElement.querySelector('.upload-progress-value').style.strokeDasharray = '0 100';
                    return;
                }

                progressElement.classList.remove('d-none');
                const progressValue = progressElement.querySelector('.upload-progress-value');
                if (item.progress.percent === null) {
                    progressValue.style.strokeDasharray = '0 100';
                    progressElement.removeAttribute('aria-valuenow');
                } else {
                    progressValue.style.strokeDasharray = item.progress.percent + ' 100';
                    progressElement.setAttribute('aria-valuenow', item.progress.percent);
                }
                progressElement.setAttribute('aria-valuetext', item.progress.message);
                const tooltip = item.progress.percent === null
                    ? item.progress.message
                    : item.progress.message + ': ' + item.progress.percent + '%';
                updateTooltip(progressElement, tooltip);
            });

            if (!list?.hasAttribute('data-active-only') || data.archives.some(item => item.processing)) {
                setTimeout(checkStatuses, 10000, fetchUrl, list);
            }
        })
        .catch(error => {
            console.error(error);
            setTimeout(checkStatuses, 20000, fetchUrl, list);
        });
}

function updateLiveUploadProgress(row, item) {
    const container = row.querySelector('[data-upload-progress]');
    container.classList.toggle('d-none', !item.processing);
    if (!item.processing) return;

    const {progress} = item;
    const stage = container.querySelector('[data-upload-stage]');
    const message = progress?.message || 'Processing upload';
    if (stage.textContent !== message) stage.textContent = message;

    const count = container.querySelector('[data-upload-count]');
    const meter = container.querySelector('[data-upload-meter]');
    meter.hidden = !progress?.total;
    count.textContent = progress?.total ? `${progress.completed} / ${progress.total} files` : '';
    if (progress?.total) {
        meter.max = progress.total;
        meter.value = progress.completed;
        meter.setAttribute('aria-label', message);
    }

    const file = container.querySelector('[data-upload-file]');
    file.hidden = !progress?.current_file;
    file.textContent = progress?.current_file || '';
}

document.querySelectorAll('[data-upload-status-url]').forEach(list => {
    checkStatuses(list.dataset.uploadStatusUrl, list);
});

function updateTooltip(element, message) {
    element.setAttribute('title', message || '');
    element.setAttribute('data-bs-original-title', message || '');
    if (window.bootstrap && bootstrap.Tooltip) {
        const tooltip = bootstrap.Tooltip.getInstance(element);
        if (tooltip) {
            tooltip.dispose();
            new bootstrap.Tooltip(element);
        }
    }
}
