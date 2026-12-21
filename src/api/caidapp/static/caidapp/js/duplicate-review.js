(() => {
    const form = document.getElementById('duplicate-delete-form');
    if (!form) return;
    const note = document.getElementById('retained-note');
    const summary = document.getElementById('duplicate-changes');
    const choices = [...document.querySelectorAll('.duplicate-field-choice input')];
    const original = choices.find(input => input.name === 'note_source' && !input.value);
    const originalNote = original ? original.dataset.originalNote : note.defaultValue;
    function summarize() {
        const changes = choices.filter(input => input.checked && input.value)
            .map(input => input.dataset.fieldLabel + ' from file ' + input.dataset.fileNumber);
        if (note.value !== originalNote && !choices.some(input => input.name === 'note_source' && input.checked)) {
            changes.push('Edited note');
        }
        summary.hidden = !changes.length;
        summary.textContent = changes.join(' · ');
    }
    for (const link of document.querySelectorAll('[data-change-keeper]')) {
        link.addEventListener('click', event => {
            if (!summary.hidden && !confirm('Changing the media file resets your metadata choices and note. Continue?')) {
                event.preventDefault();
            }
        });
    }
    for (const input of choices) {
        input.onchange = () => {
            if (input.name === 'note_source') {
                note.value = input.value ? input.closest('label').querySelector('.duplicate-fact-value').textContent : originalNote;
            }
            summarize();
        };
    }
    note.oninput = () => {
        for (const input of choices) {
            if (input.name === 'note_source') input.checked = note.value === originalNote && !input.value;
        }
        summarize();
    };
    summarize();
})();
