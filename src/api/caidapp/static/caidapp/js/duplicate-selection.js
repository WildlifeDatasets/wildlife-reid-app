(() => {
    function bindSelection() {
        const form = document.getElementById('duplicate-bulk-form');
        if (!form) return;
        const selectPage = document.getElementById('duplicate-select-page');
        const items = Array.from(document.querySelectorAll('.duplicate-select'));
        const count = document.getElementById('duplicate-selection-count');
        const preview = form.querySelector('[value="selected"]');
        if (!selectPage || !count || !preview) return;
        function updateSelection() {
            const selected = items.filter(item => item.checked).length;
            preview.disabled = selected === 0;
            selectPage.disabled = !items.length;
            selectPage.checked = selected > 0 && selected === items.length;
            selectPage.indeterminate = selected > 0 && selected < items.length;
            count.textContent = selected + ' selected';
        }
        selectPage.addEventListener('change', () => {
            for (const item of items) item.checked = selectPage.checked;
            updateSelection();
        });
        for (const item of items) item.addEventListener('change', updateSelection);
        updateSelection();
    }
    bindSelection();
    document.addEventListener('workspace:refreshed', bindSelection);
})();

(() => {
    function bindQuickReview() {
        const dialog = document.querySelector('.duplicate-confirm-dialog');
        if (!dialog?.showModal) return;
        const cancel = dialog.querySelector('[data-cancel]');
        const confirm = dialog.querySelector('[data-confirm-remove]');
        const error = dialog.querySelector('[data-confirm-error]');
        const impact = dialog.querySelector('[data-confirm-impact]');
        const keep = dialog.querySelector('[data-confirm-keep]');
        const review = dialog.querySelector('[data-open-review]');
        const csrf = document.querySelector('#duplicate-bulk-form [name=csrfmiddlewaretoken]');
        let preview;
        let saving = false;

        cancel.onclick = () => dialog.close();
        dialog.oncancel = event => { if (saving) event.preventDefault(); };
        dialog.onclose = () => preview?.abort();

        function fail(message) {
            error.textContent = message;
            error.hidden = false;
            confirm.disabled = true;
        }

        for (const button of document.querySelectorAll('[data-accept-group]')) {
            button.hidden = false;
            button.onclick = async () => {
                const group = button.closest('.duplicate-proposal');
                const keeper = group.querySelector('[data-role=keep]');
                const remove = [...group.querySelectorAll('[data-role=delete]')].map(item => Number(item.dataset.file));
                const url = group.querySelector('[data-review]').href;
                review.href = url;
                keep.textContent = 'Checking the group…';
                impact.textContent = '';
                error.hidden = true;
                confirm.disabled = true;
                confirm.textContent = 'Remove ' + remove.length + (remove.length === 1 ? ' copy' : ' copies');
                dialog.showModal();
                preview = new AbortController();
                const {signal} = preview;
                try {
                    const response = await fetch(url + '?format=json&group=1', {signal, cache: 'no-store'});
                    if (!response.ok) throw new Error();
                    const {plan, token, kind, error: reason} = await response.json();
                    if (signal.aborted) return;
                    if (!token || !plan || !['byte_exact', 'pixel_exact'].includes(kind) ||
                        plan.keep_id !== Number(keeper.dataset.file) || plan.remove_ids.length !== remove.length ||
                        !remove.every(id => plan.remove_ids.includes(id))) {
                        keep.textContent = '';
                        fail(reason || 'The group changed. Review it again before removing files.');
                        return;
                    }
                    const number = [...group.querySelectorAll('.duplicate-members > li')].indexOf(keeper) + 1;
                    keep.textContent = 'Keep file ' + number + ' · ' + keeper.querySelector('[data-filename]').textContent +
                        ' (' + keeper.querySelector('.identity-muted').textContent + ').';
                    impact.textContent = 'Permanently delete the other ' + remove.length +
                        (remove.length === 1 ? ' media file and its observations.' : ' media files and their observations.') +
                        (plan.total_difference_count ? ' Metadata differs. No annotations or notes will be transferred.' : '');
                    confirm.onclick = () => save(url, token);
                    confirm.disabled = false;
                } catch (err) {
                    if (signal.aborted) return;
                    keep.textContent = '';
                    fail('Unable to verify this group. Open the review to check it.');
                }
            };
        }

        async function save(url, token) {
            saving = true;
            confirm.disabled = cancel.disabled = review.hidden = true;
            confirm.textContent = 'Removing…';
            try {
                const response = await fetch(url, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf.value},
                    body: JSON.stringify({token}),
                });
                const result = await response.json();
                if (response.ok && result.status === 'ok') {
                    location.reload();
                    return;
                }
                fail(result.error || 'Review the refreshed group before trying again.');
            } catch {
                fail('Unable to verify the result. Refresh the list before trying again.');
            }
            saving = false;
            cancel.disabled = review.hidden = false;
            confirm.textContent = 'Remove copies';
        }
    }
    bindQuickReview();
    document.addEventListener('workspace:refreshed', bindQuickReview);
})();
