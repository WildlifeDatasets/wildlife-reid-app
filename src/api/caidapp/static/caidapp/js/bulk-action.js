// Read the value from the submitted form, not similarly named search filters.
function bulkChangeLabel(button) {
    const field = button.dataset.bulkField;
    if (!field) return button.textContent.trim();
    const input = button.form.elements.namedItem(field);
    if (input.type === 'checkbox') {
        return (input.checked ? 'Enable ' : 'Disable ') + button.dataset.bulkLabel;
    }
    const label = button.dataset.bulkLabel;
    return input.value ? 'Set ' + label + ' to “' + input.selectedOptions[0].text.trim() + '”' : 'Clear ' + label;
}

function confirmMediaChange(button, scope) {
    const field = button.dataset.bulkField;
    let message = button.dataset.confirmMessage;
    if (field) {
        message = bulkChangeLabel(button) + '?';
        if (field === 'taxon' || field === 'taxon_verified') {
            message += ' Only the first observation in each file is edited.';
        } else {
            message += ' Files with multiple observations are skipped.';
        }
    }
    if (button.name === 'btnAppendNote') message = 'Append this note to each selected media file?';
    return !message || window.confirm(scope + '\n\n' + message);
}
