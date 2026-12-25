const form = document.getElementById("identity-code-selection-form");
const master = document.getElementById("select-all-identities");
if (form && master) {
    const checkboxes = Array.from(form.querySelectorAll(".js-identity-checkbox"));
    const count = document.getElementById("code-selected-count");
    const applySelected = document.getElementById("code-apply-selected");
    let singleId = null;

    function updateSelection() {
        const selected = checkboxes.filter(checkbox => checkbox.checked).length;
        master.checked = selected === checkboxes.length;
        master.indeterminate = selected > 0 && selected < checkboxes.length;
        count.textContent = `${selected} selected`;
        applySelected.disabled = selected === 0;
    }
    master.addEventListener("change", () => {
        checkboxes.forEach(checkbox => { checkbox.checked = master.checked; });
        updateSelection();
    });
    document.getElementById("code-clear-selection").addEventListener("click", () => {
        checkboxes.forEach(checkbox => { checkbox.checked = false; });
        updateSelection();
    });
    form.addEventListener("change", updateSelection);
    form.addEventListener("submit", event => {
        singleId = event.submitter?.dataset.identityId || null;
        const selected = checkboxes.filter(checkbox => checkbox.checked).length;
        const confirmation = event.submitter?.dataset.confirm ||
            `Apply ${selected} selected suggestions? Names and codes will be updated as shown.`;
        if ((!singleId && !selected) || !window.confirm(confirmation)) event.preventDefault();
    });
    form.addEventListener("formdata", event => {
        const selectedIds = singleId ? [singleId] : checkboxes.filter(checkbox => checkbox.checked).map(checkbox => checkbox.value);
        const selected = new Set(selectedIds);
        event.formData.delete("identity_ids");
        event.formData.set("identity_ids_json", JSON.stringify(selectedIds));
        checkboxes.forEach(checkbox => {
            if (!selected.has(checkbox.value)) event.formData.delete("expected_" + checkbox.value);
        });
    });
    updateSelection();
}

document.querySelectorAll("form[data-code-confirm]").forEach(form => {
    form.addEventListener("submit", event => {
        if (!window.confirm(form.dataset.codeConfirm)) event.preventDefault();
    });
});
document.querySelectorAll("form[data-code-start]").forEach(form => {
    form.addEventListener("submit", () => {
        form.querySelector("button[type=submit]").disabled = true;
    });
});

const progress = document.querySelector(".code-progress[data-status-url]");
if (progress) {
    const meter = document.getElementById("identity-code-suggestions-progress-bar");
    const meta = document.getElementById("identity-code-suggestions-progress-meta");
    const message = document.getElementById("identity-code-suggestions-status-message");
    const renderProgress = state => {
        const total = Number(state.total || 0);
        const current = Number(state.current || 0);
        if (total > 0) {
            meter.value = Math.max(0, Math.min(100, Math.round(current / total * 100)));
            meta.textContent = `Checked ${current} of ${total} identities · ${Number(state.matches || 0)} matches`;
        } else {
            meter.removeAttribute("value");
            meta.textContent = "Preparing worker state…";
        }
        if (state.message) message.textContent = state.message;
    };
    const pollStatus = async () => {
        try {
            const response = await fetch(progress.dataset.statusUrl, {
                signal: AbortSignal.timeout?.(20000), cache: "no-store",
                headers: {"X-Requested-With": "XMLHttpRequest"}, credentials: "same-origin"
            });
            if (!response.ok) throw new Error("Status unavailable");
            const state = await response.json();
            renderProgress(state.progress || {});
            if (state.status === "success" && state.redirect_url) {
                window.location.href = state.redirect_url;
            } else if (["error", "cancelled", "idle"].includes(state.status)) {
                window.location.reload();
            } else {
                window.setTimeout(pollStatus, 1500);
            }
        } catch {
            meta.textContent = "Could not refresh progress. Retrying…";
            window.setTimeout(pollStatus, 2500);
        }
    };
    renderProgress(JSON.parse(document.getElementById("identity-code-suggestions-initial-progress").textContent));
    pollStatus();
}
