const identityForm = document.getElementById("identity-bulk-form");
if (identityForm) {
    const master = identityForm.querySelector(".js-select-all-identities");
    if (master) {
        const checkboxes = Array.from(identityForm.querySelectorAll(".js-identity-checkbox"));
        const count = document.getElementById("identity-selection-count");
        const actions = identityForm.querySelectorAll("button[name=bulk_action], .js-clear-identity-selection");
        const compare = identityForm.querySelector(".js-compare-identities");
        function updateSelection() {
            const checked = checkboxes.filter(checkbox => checkbox.checked);
            const selected = checked.length;
            compare.hidden = selected !== 2;
            if (!compare.hidden) {
                const url = new URL(compare.dataset.url, location.href);
                for (const [index, slot] of ["a", "b"].entries()) {
                    url.searchParams.set(slot + "_kind", "identity");
                    url.searchParams.set(slot + "_id", checked[index].value);
                }
                url.searchParams.set("next", location.pathname + location.search);
                compare.href = url.href;
            } else {
                compare.removeAttribute("href");
            }
            count.hidden = !selected;
            count.textContent = `${selected} selected`;
            master.checked = selected === checkboxes.length;
            master.indeterminate = selected > 0 && selected < checkboxes.length;
            actions.forEach(action => { action.hidden = selected === 0; });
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
        window.addEventListener("pageshow", updateSelection);
        document.addEventListener("browse:restore", updateSelection);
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
