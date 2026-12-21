function checkStatuses(fetchUrl, list = null) {
    const progressElements = list
        ? list.querySelectorAll('[data-archive-id]')
        : document.querySelectorAll('.upload-progress[data-archive-id]');
    const archiveIds = Array.from(progressElements).map(element => element.dataset.archiveId);
    if (!archiveIds.length) return;

    const warning = list?.previousElementSibling?.matches('[data-upload-warning]') ? list.previousElementSibling : null;
    const requestUrl = new URL(fetchUrl, window.location.href);
    requestUrl.searchParams.set('ids', archiveIds.join(','));
    const rows = new Map(Array.from(progressElements, element => [Number(element.dataset.archiveId), element]));
    fetch(requestUrl, {signal: AbortSignal.timeout?.(20000), cache: 'no-store'})
        .then(response => {
            if (!response.ok) throw new Error('Upload status request failed');
            return response.json();
        })
        .then(data => {
            const notice = list?.querySelector('[data-upload-refresh]');
            if (notice) {
                const archive = data.archives.find(item => rows.has(item.id));
                if (!archive) throw new Error('Upload status unavailable');
                if (!archive.processing) {
                    // Fetch the final counts and next action from the authorized archive view.
                    window.location.reload();
                    return;
                }
                const message = 'Progress updates automatically. You can leave this page.';
                if (notice.textContent !== message) notice.textContent = message;
            }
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

            if (warning) warning.hidden = true;
            if (!list?.hasAttribute('data-active-only') || data.archives.some(item => item.processing)) {
                setTimeout(checkStatuses, 30000, fetchUrl, list);
            }
        })
        .catch(() => {
            const notice = warning || list?.querySelector('[data-upload-refresh]');
            const message = 'Upload progress may be out of date. Retrying automatically.';
            if (notice && notice.textContent !== message) notice.textContent = message;
            if (notice) notice.hidden = false;
            setTimeout(checkStatuses, 30000, fetchUrl, list);
        });
}

const processingSteps = [
    ['Prepare media', ['prepare_metadata', 'read_exif', 'read_ocr', 'normalize_media', 'video_previews', 'load_metadata', 'register_media']],
    ['Detect objects', ['detection']],
    ['Classify objects', ['classification']],
    ['Create previews', ['previews']],
    ['Save results', ['finalize', 'import_results']],
];

function showTimeline(list, progress) {
    const plan = progress.stages || [];
    const steps = processingSteps.filter(([, keys]) =>
        !plan.length || keys.includes('import_results') || keys.some(key => plan.includes(key)));
    const current = steps.findIndex(([, keys]) => keys.includes(progress.stage));
    list.hidden = current < 0;
    if (list.hidden) return;
    list.replaceChildren(...steps.map(([label], index) => {
        const step = document.createElement('li');
        if (index === current) step.setAttribute('aria-current', 'step');
        step.textContent = (index < current ? '✓ ' : index === current ? '● ' : '○ ') + label;
        return step;
    }));
}

function uploadDuration(seconds) {
    if (seconds < 60) return seconds + 's';
    const minutes = Math.floor(seconds / 60);
    return minutes < 60 ? minutes + 'm ' + seconds % 60 + 's' :
        Math.floor(minutes / 60) + 'h ' + minutes % 60 + 'm';
}

function updateLiveUploadProgress(row, item) {
    const container = row.querySelector('[data-upload-progress]');
    if (!container) return;
    const progress = item.progress || {};
    const capture = progress.capture_times;
    container.classList.toggle('d-none', !item.processing && !capture);
    if (!item.processing && !capture) {
        delete container.dataset.lastPercent;
        const timeline = container.querySelector('[data-upload-timeline]');
        if (timeline) delete timeline.dataset.plan;
        return;
    }

    const stage = container.querySelector('[data-upload-stage]');
    const message = progress.message || 'Waiting for processing updates';
    if (stage.textContent !== message) stage.textContent = message;

    // Keep the last known overall value during the preparation → inference handoff.
    const meter = container.querySelector('[data-upload-meter]');
    meter.hidden = progress.stage === 'failed' && !container.classList.contains('upload-live-compact');
    if (item.processing && container.dataset.lastPercent === '100') delete container.dataset.lastPercent;
    if (Number.isFinite(progress.percent)) container.dataset.lastPercent = progress.percent;
    const percent = container.dataset.lastPercent;
    if (percent === undefined && progress.stage === 'failed') meter.value = 0;
    else if (percent === undefined) meter.removeAttribute('value');
    else meter.value = Number(percent);
    container.querySelector('[data-upload-percent]').textContent =
        meter.hidden || percent === undefined ? '' : 'Overall ' + percent + '%';

    const classification = container.querySelector('[data-upload-classification]');
    if (classification) {
        const status = progress.classification_state === 'failed' ? 'Failed'
            : progress.classification_percent != null ? progress.classification_percent + '%' : 'Awaiting progress';
        classification.textContent = capture && (capture.initial || progress.classification_state === 'running')
            ? 'Detection and classification · ' + status : '';
    }
    const captureLine = container.querySelector('[data-upload-capture]');
    if (captureLine) {
        const states = {queued: 'Queued', running: 'Running', done: 'Complete (including sequences)', failed: 'Failed'};
        if (capture) {
            const count = capture.total ? ' · ' + capture.processed + ' / ' + capture.total + ' media files' : '';
            const unavailable = capture.failed ? ' · ' + capture.failed + ' unavailable or failed' : '';
            captureLine.textContent = (capture.read_ocr ? 'Capture times (OCR)' : 'Capture times')
                + ' · ' + (states[capture.state] || capture.state) + count + unavailable
                + (capture.error ? ' · ' + capture.error : '');
        } else {
            captureLine.textContent = '';
        }
    }

    const counted = progress.total > 0 && progress.stage !== 'finalize';
    container.querySelector('[data-upload-count]').textContent = counted
        ? progress.completed + ' / ' + progress.total + (progress.stage === 'video_previews' ? ' videos' : ' media files in this stage') : '';
    const stageMeter = container.querySelector('[data-stage-meter]');
    if (stageMeter) {
        stageMeter.hidden = !counted;
        if (counted) {
            stageMeter.max = progress.total;
            stageMeter.value = progress.completed;
            stageMeter.setAttribute('aria-label', message);
        }
        const timeline = container.querySelector('[data-upload-timeline]');
        if (progress.stages) timeline.dataset.plan = progress.stages.join(',');
        const stages = timeline.dataset.plan?.split(',');
        showTimeline(timeline, {...progress, stages});
    }

    const objects = [];
    if (progress.detected != null) objects.push(progress.detected + ' detected');
    if (progress.classified != null) objects.push(progress.classified + ' classified');
    container.querySelector('[data-upload-objects]').textContent = objects.length ? 'Objects · ' + objects.join(' · ') : '';
    const time = container.querySelector('[data-upload-time]');
    if (progress.elapsed != null) {
        // Never step backwards when the server's value lags the local clock by request latency.
        time.dataset.elapsedBase = Math.max(progress.elapsed, localElapsed(time) ?? 0);
        time.dataset.elapsedAt = performance.now();
    } else {
        delete time.dataset.elapsedBase;
    }
    if (progress.stage_remaining) time.dataset.remaining = progress.stage_remaining;
    else delete time.dataset.remaining;
    renderUploadTime(time);
    const file = container.querySelector('[data-upload-file]');
    file.hidden = !progress.current_file;
    file.textContent = progress.current_file || '';
}

function localElapsed(time) {
    if (time.dataset.elapsedBase === undefined) return null;
    return Number(time.dataset.elapsedBase)
        + Math.floor((performance.now() - Number(time.dataset.elapsedAt)) / 1000);
}

function renderUploadTime(time) {
    const timing = [];
    const elapsed = localElapsed(time);
    if (elapsed !== null) timing.push('Elapsed ' + uploadDuration(elapsed));
    if (time.dataset.remaining) timing.push('About ' + uploadDuration(Number(time.dataset.remaining)) + ' left in this stage');
    const text = timing.join(' · ');
    if (time.textContent !== text) time.textContent = text;
}

document.querySelectorAll('[data-upload-status-url]').forEach(list => {
    checkStatuses(list.dataset.uploadStatusUrl, list);
});

// Tick elapsed time locally every second; the server is polled every 30 seconds.
setInterval(() => {
    document.querySelectorAll('[data-upload-progress]:not(.d-none) [data-upload-time]').forEach(renderUploadTime);
}, 1000);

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
