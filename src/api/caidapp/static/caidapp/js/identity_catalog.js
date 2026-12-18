const identityForm = document.getElementById("identity-bulk-form");
if (identityForm) {
    const master = identityForm.querySelector(".js-select-all-identities");
    if (master) {
        const checkboxes = Array.from(identityForm.querySelectorAll(".js-identity-checkbox"));
        const count = document.getElementById("identity-selection-count");
        const actions = identityForm.querySelectorAll("button[name=bulk_action]");
        function updateSelection() {
            const selected = checkboxes.filter(checkbox => checkbox.checked).length;
            count.textContent = `${selected} selected`;
            master.checked = selected === checkboxes.length;
            master.indeterminate = selected > 0 && selected < checkboxes.length;
            actions.forEach(action => { action.disabled = selected === 0; });
        }
        master.addEventListener("change", () => {
            checkboxes.forEach(checkbox => { checkbox.checked = master.checked; });
            updateSelection();
        });
        identityForm.querySelector(".js-clear-identity-selection").addEventListener("click", () => {
            checkboxes.forEach(checkbox => { checkbox.checked = false; });
            updateSelection();
        });
        identityForm.addEventListener("change", updateSelection);
        updateSelection();
    }
}

document.querySelectorAll(".js-identity-code-suggestions-link").forEach(link => {
    link.addEventListener("click", event => {
        if (link.dataset.loading) {
            event.preventDefault();
            return;
        }
        link.dataset.loading = "true";
        link.setAttribute("aria-disabled", "true");
        link.textContent = "Code suggestions (starting…)";
    });
});
