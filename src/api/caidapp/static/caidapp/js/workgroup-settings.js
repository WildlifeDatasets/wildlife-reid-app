const workgroupSettings = document.getElementById('workgroup-settings-form');
if (workgroupSettings) {
    const { identification_model: model, detection_model_path: path, detection_model_architecture: architecture } = workgroupSettings.elements;
    const warning = document.getElementById('model-change');
    const summary = path.closest('details').querySelector('summary span');
    function updateModels() {
        warning.hidden = model.value === workgroupSettings.dataset.savedModel;
        summary.textContent = path.value.trim() ? architecture.value : 'Whole media file';
    }
    workgroupSettings.addEventListener('input', updateModels);
    window.addEventListener('pageshow', updateModels);
    updateModels();
    workgroupSettings.addEventListener('submit', event => {
        if (model.value !== workgroupSettings.dataset.savedModel &&
            !window.confirm('Save this model change and schedule an identification refresh?')) {
            event.preventDefault();
        }
    });
}

const grants = document.getElementById('member-grants');
if (grants) {
    const observer = grants.form.elements.is_observer;
    function updateGrants() {
        grants.disabled = grants.hidden = observer.checked;
    }
    observer.addEventListener('change', updateGrants);
    window.addEventListener('pageshow', updateGrants);
    updateGrants();
}

const memberSearch = document.querySelector('.workgroup-search');
if (memberSearch) {
    const input = memberSearch.querySelector('input');
    const status = memberSearch.querySelector('[role="status"]');
    const rows = [...document.querySelectorAll('#members .workgroup-member')];
    function filterMembers() {
        const query = input.value.trim().toLowerCase();
        let count = 0;
        for (const row of rows) {
            row.hidden = !row.querySelector('.workgroup-person').textContent.toLowerCase().includes(query);
            if (!row.hidden) count++;
        }
        status.textContent = query ? count + ' of ' + rows.length + ' members' : rows.length + ' members';
    }
    input.addEventListener('input', filterMembers);
    window.addEventListener('pageshow', filterMembers);
    memberSearch.hidden = false;
    filterMembers();
}
