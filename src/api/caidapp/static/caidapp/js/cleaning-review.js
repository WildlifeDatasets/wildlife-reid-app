(() => {
    'use strict';
    // Store navigation only. Skipping never posts a review decision.
    const read = key => {
        try { return JSON.parse(localStorage.getItem('cleaning:' + key)) || {}; }
        catch { return {}; }
    };
    const save = (key, state) => {
        try { localStorage.setItem('cleaning:' + key, JSON.stringify(state)); }
        catch { /* Navigation still works without browser storage. */ }
    };
    const resume = document.querySelector('[data-resume]');
    if (resume) {
        const {path, status} = read(resume.dataset.resume);
        if (path && /^\/[^/\\]+\/duplicate-matches\/[a-f0-9-]+\/review\/$/.test(path)) {
            resume.href = path;
            resume.hidden = false;
        }
        const filter = document.querySelector('#proposal-status');
        if (filter && status && !location.search && [...filter.options].some(o => o.value === status)) {
            filter.value = status;
            if (status !== 'pending') location.replace('?status=' + encodeURIComponent(status));
        }
        document.addEventListener('submit', event => {
            if (event.target.id === 'duplicate-status-filter') {
                save(resume.dataset.resume, {...read(resume.dataset.resume), status: event.target.elements.status.value});
            }
        });
        return;
    }
    const nav = document.querySelector('[data-cleaning-nav]');
    if (!nav) return;
    const scope = nav.dataset.scope;
    const state = read(scope);
    const previous = nav.querySelector('[data-previous]');
    const next = nav.querySelector('[data-next]');
    const skip = nav.querySelector('[data-skip]');
    document.addEventListener('keydown', event => {
        if (event.defaultPrevented || event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
            event.shiftKey || nav.hidden || document.querySelector('.modal.show, dialog[open]') ||
            event.target.closest('input, textarea, select, [contenteditable], [role="combobox"]')) return;
        const button = new Map([['ArrowLeft', previous], ['ArrowRight', next], ['s', skip]]).get(event.key);
        if (button && !button.disabled) {
            event.preventDefault();
            button.click();
        }
    });
    if (nav.dataset.current) {
        save(scope, {...state, path: location.pathname});
        document.addEventListener('submit', event => {
            if (!event.defaultPrevented) save(scope, {...state, path: next?.pathname});
        });
        return;
    }

    const dialog = document.querySelector('#cleaning-correction');
    if (dialog && dialog.showModal) {
        const form = dialog.querySelector('form');
        dialog.querySelector('[data-close]').onclick = () => dialog.close();
        document.querySelectorAll('[data-correct]').forEach(button => {
            button.hidden = false;
            button.onclick = () => {
                form.reset();
                const fields = button.form.elements;
                form.elements.observation_id.value = fields.observation_id?.value || '';
                form.elements.suspicious_mediafile_id.value = fields.suspicious_mediafile_id.value;
                dialog.querySelector('[data-target]').textContent = 'Observation #' + button.dataset.correct;
                dialog.showModal();
            };
        });
    }

    const groups = new Map();
    document.querySelectorAll('[data-review-key]').forEach(card => {
        // Multiple methods can supply evidence for the same unordered pair.
        const key = card.dataset.reviewKey.split('-').sort().join('-');
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(card);
    });
    const keys = [...groups.keys()];
    if (!keys.length) return;
    const mode = nav.querySelector('[data-mode]');
    const position = nav.querySelector('[data-position]');
    let index = keys.indexOf(state.key);
    if (index < 0) index = Math.min(state.index || 0, keys.length - 1);
    const params = new URLSearchParams(location.search);
    const resolved = params.get('show_resolved') === '1';
    const layout = params.get('layout') === 'rows' ? 'rows' : 'cards';
    if (document.querySelector('#similar-pairs-filter-form') && !location.search && (state.layout === 'rows' || state.resolved)) {
        if (state.layout === 'rows') params.set('layout', 'rows');
        if (state.resolved) params.set('show_resolved', '1');
        location.replace('?' + params);
        return;
    }
    let list = state.list ?? (resolved || layout === 'rows');
    const rows = document.querySelectorAll('.review-results-section, .outlier-result, [data-pair-index]');
    const bulk = document.querySelector('#bulk-similar-merge-form');
    function remember() {
        save(scope, {key: keys[index], index, list, layout, resolved});
    }
    function render(scroll) {
        const current = groups.get(keys[index]);
        nav.hidden = false;
        position.textContent = list
            ? keys.length + ' ' + nav.dataset.unit + (keys.length === 1 ? '' : 's') + ' to review'
            : (index + 1) + ' of ' + keys.length + ' pending' + (current.length > 1 ? ' · ' + current.length + ' matches' : '');
        previous.disabled = list || !index;
        next.disabled = list || index === keys.length - 1;
        skip.disabled = list || keys.length < 2;
        mode.textContent = list ? 'Resume review' : 'Show list';
        document.querySelectorAll('.similar-pair-selection, #similar-pairs-filter-form').forEach(el => el.hidden = !list);
        if (bulk) bulk.hidden = !list;
        rows.forEach(row => row.hidden = !list && !current.some(card => row.contains(card)));
        remember();
        if (scroll) {
            nav.scrollIntoView({block: 'start'});
            if (!list) {
                current[0].tabIndex = -1;
                current[0].focus({preventScroll: true});
            }
        }
    }
    previous.onclick = () => { index--; render(true); };
    next.onclick = () => { index++; render(true); };
    skip.onclick = () => { index = (index + 1) % keys.length; render(true); };
    mode.onclick = () => {
        if (list && bulk && document.querySelector('input[name="pairs"]:checked')) {
            if (!confirm('Clear the bulk selection and resume individual review?')) return;
            document.querySelectorAll('input[name="pairs"]:checked').forEach(input => input.click());
        }
        list = !list;
        render(true);
    };
    document.addEventListener('click', event => {
        const card = event.target.closest('[data-review-key]');
        if (!card) return;
        index = keys.indexOf(card.dataset.reviewKey.split('-').sort().join('-'));
        remember();
    });
    // Record the choice before a GET submission, including clearing the last filter.
    document.querySelector('#similar-pairs-filter-form')?.addEventListener('change', event => {
        if (event.target.name === 'show_resolved') {
            save(scope, {...read(scope), resolved: event.target.checked, list: true});
        }
    }, true);
    render(Boolean(state.key && !list));
})();
