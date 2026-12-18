const workgroupSettings = document.getElementById('workgroup-settings-form');
const identificationModel = workgroupSettings.elements.identification_model;
const initialModel = workgroupSettings.dataset.savedModel;

workgroupSettings.addEventListener('submit', event => {
    if (identificationModel.value !== initialModel &&
        !window.confirm('Save this model change and schedule an identification refresh?')) {
        event.preventDefault();
    }
});
