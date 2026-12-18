const filenameForm = document.getElementById("filename-metadata-form");
const directoryMappingInput = document.getElementById("id_directory_mapping");
const savedRoles = JSON.parse(document.getElementById("filename-directory-roles").textContent);
const roleSelects = Array.from(filenameForm.querySelectorAll("[data-filename-role]"));
const applyButton = filenameForm.querySelector("[data-filename-apply]");

for (const select of roleSelects) {
    const savedRole = Object.keys(savedRoles).find(role => String(savedRoles[role]) === select.dataset.filenameRole);
    if (savedRole && Array.from(select.options).some(option => option.value === savedRole)) {
        select.value = savedRole;
    }
}

filenameForm.addEventListener("change", event => {
    const selectedRole = event.target;
    if (roleSelects.includes(selectedRole) && selectedRole.value) {
        for (const select of roleSelects) {
            if (select !== selectedRole && select.value === selectedRole.value) select.value = "";
        }
    }
});

if (applyButton) {
    const requireNewPreview = () => {
        applyButton.disabled = true;
        filenameForm.querySelector("[data-filename-preview-notice]").textContent =
            "Preview the updated settings before applying.";
    };
    filenameForm.addEventListener("input", requireNewPreview);
    filenameForm.addEventListener("change", requireNewPreview);
}

filenameForm.addEventListener("submit", () => {
    const mapping = {};
    for (const select of roleSelects) {
        if (select.value) mapping[select.value] = Number(select.dataset.filenameRole);
    }
    directoryMappingInput.value = JSON.stringify(mapping);
});

filenameForm.querySelector("[data-filename-preview]")?.focus();
