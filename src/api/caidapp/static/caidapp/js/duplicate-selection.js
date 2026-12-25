(() => {
    document.addEventListener('change', event => {
        if (event.target.id === 'proposal-status') event.target.form.requestSubmit();
    });

    const choices = new Map();
    const drafts = new Map();

    function bindQuickReview() {
        for (const group of document.querySelectorAll('.duplicate-proposal')) {
            const radios = [...group.querySelectorAll('[data-keeper]')];
            if (!radios.length) continue;
            const note = group.querySelector('[data-note]');
            const fields = new Map();
            for (const input of group.querySelectorAll('[data-pick]')) {
                const field = input.dataset.pick;
                if (!fields.has(field)) fields.set(field, []);
                fields.get(field).push(input);
            }
            function select(keeper) {
                let noteSource = keeper;
                for (const [field, inputs] of fields) {
                    const original = inputs.find(input => input.value === keeper.value);
                    const alternatives = inputs.filter(input => original && input.hasAttribute('data-copyable')
                        && input.dataset.key !== original.dataset.key);
                    const name = inputs[0].name;
                    const selected = alternatives.find(input => input.value === choices.get(name));
                    if (!selected) choices.delete(name);
                    for (const input of inputs) {
                        input.disabled = !alternatives.length || (input !== original && !alternatives.includes(input));
                        input.checked = input === (selected || original) && !(field === "note" && drafts.has(group.id));
                        const reason = input.closest('dd').querySelector('.duplicate-reason');
                        if (!reason) continue;
                        if (!input.disabled) reason.textContent = '';
                        else if (!original) reason.textContent = 'Kept file needs one eligible observation';
                        else if (input === original) reason.textContent = 'No eligible alternative';
                        else if (input.dataset.key === original.dataset.key) reason.textContent = 'Same as kept file';
                        else reason.textContent = field === 'identities' || field === 'taxa'
                            ? 'No eligible assignment' : 'No value to copy';
                        const row = input.closest('[data-field]');
                        if (reason.textContent) row.title = reason.textContent;
                        else row.removeAttribute('title');
                    }
                    if (field === 'note' && selected) noteSource = radios.find(r => r.value === selected.value);
                }
                note.value = drafts.get(group.id) ?? noteSource.dataset.originalNote;
            }
            note.oninput = () => {
                drafts.set(group.id, note.value);
                for (const input of fields.get('note') || []) {
                    choices.delete(input.name);
                    input.checked = false;
                }
            };
            group.onchange = event => {
                const input = event.target;
                if (!input.matches('[data-keeper], [data-pick]')) return;
                if (input.dataset.pick === 'note') drafts.delete(group.id);
                choices.set(input.name, input.value);
                select(group.querySelector('[data-keeper]:checked'));
            };
            const saved = radios.find(item => choices.get(item.name) === item.value);
            if (saved) saved.checked = true;
            select(saved || radios.find(item => item.checked) || radios[0]);
        }

        const dialog = document.querySelector('.duplicate-confirm-dialog');
        if (!dialog?.showModal) return;
        const cancel = dialog.querySelector('[data-cancel]');
        const confirm = dialog.querySelector('[data-confirm-remove]');
        const error = dialog.querySelector('[data-confirm-error]');
        const impact = dialog.querySelector('[data-confirm-impact]');
        const keep = dialog.querySelector('[data-confirm-keep]');
        const values = dialog.querySelector('[data-confirm-values]');
        const csrf = dialog.querySelector('[name=csrfmiddlewaretoken]');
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
                const keeper = group.querySelector('[data-keeper]:checked')?.closest('[data-file]');
                if (!keeper) return;
                const remove = [...group.querySelectorAll('[data-file]')]
                    .filter(item => item !== keeper).map(item => Number(item.dataset.file));
                const url = new URL(group.dataset.endpoint, location.href);
                url.searchParams.set('keep', keeper.dataset.file);
                const take = {};
                for (const input of group.querySelectorAll('[data-pick]:enabled:checked')) {
                    if (input.value !== keeper.dataset.file) take[input.dataset.pick] = Number(input.value);
                }
                const edits = {take};
                if (drafts.has(group.id)) edits.note = drafts.get(group.id);
                values.replaceChildren();
                values.hidden = true;
                keep.textContent = 'Checking the group…';
                impact.textContent = '';
                error.hidden = true;
                confirm.disabled = true;
                confirm.textContent = 'Remove ' + remove.length + (remove.length === 1 ? ' copy' : ' copies');
                dialog.showModal();
                preview = new AbortController();
                const {signal} = preview;
                try {
                    const previewUrl = new URL(url);
                    for (const [field, source] of Object.entries(take)) {
                        previewUrl.searchParams.set('take_' + field, source);
                    }
                    previewUrl.searchParams.set('format', 'json');
                    previewUrl.searchParams.set('group', '1');
                    const response = await fetch(previewUrl, {signal, cache: 'no-store'});
                    if (!response.ok) throw new Error();
                    const {plan, token, kind, transfers = [], error: reason} = await response.json();
                    if (signal.aborted) return;
                    if (!token || !plan || !['byte_exact', 'pixel_exact'].includes(kind) ||
                        plan.keep_id !== Number(keeper.dataset.file) || plan.remove_ids.length !== remove.length ||
                        !remove.every(id => plan.remove_ids.includes(id)) ||
                        transfers.length !== Object.keys(take).length ||
                        !transfers.every(option => take[option.field] === option.source_id)) {
                        keep.textContent = '';
                        fail(reason || 'The group changed. Review it again before removing files.');
                        return;
                    }
                    keep.textContent = 'Keep ' + keeper.querySelector('[data-filename]').textContent +
                        ' (' + keeper.querySelector('.identity-muted').textContent + ').';
                    for (const option of transfers) {
                        const row = document.createElement('li');
                        row.textContent = option.label + ' · ' + option.value + ' (from ' + option.source_name + ')';
                        values.append(row);
                    }
                    if ('note' in edits) {
                        const row = document.createElement('li');
                        row.textContent = edits.note ? 'Note · ' + edits.note : 'Clear note';
                        values.append(row);
                    }
                    values.hidden = !values.childElementCount;
                    impact.textContent = 'Permanently delete the other ' + remove.length +
                        (remove.length === 1 ? ' media file and its observations.' : ' media files and their observations.') +
                        (values.childElementCount ? ' Only the selected values above will be copied.' :
                            plan.total_difference_count ? ' The selected file keeps its own metadata.' : '');
                    confirm.onclick = () => save(url, token, edits);
                    confirm.disabled = false;
                } catch (err) {
                    if (signal.aborted) return;
                    keep.textContent = '';
                    fail('Unable to verify this group. Refresh the list and try again.');
                }
            };
        }

        async function save(url, token, edits) {
            saving = true;
            confirm.disabled = cancel.disabled = true;
            confirm.textContent = 'Removing…';
            try {
                const response = await fetch(url, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf.value},
                    body: JSON.stringify({token, edits}),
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
            cancel.disabled = false;
            confirm.textContent = 'Delete copies';
        }
    }
    bindQuickReview();
    document.addEventListener('workspace:refreshed', bindQuickReview);
})();
