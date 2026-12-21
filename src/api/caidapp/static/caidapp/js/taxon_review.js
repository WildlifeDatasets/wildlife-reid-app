const taxonForm = document.getElementById("taxon-review-form");

if (taxonForm) {
    const rows = [...taxonForm.querySelectorAll(".manual-observation")];
    const boxes = [...document.querySelectorAll(".taxon-review .manual-box")];
    const counter = document.getElementById("taxon-change-count");
    const changes = new Set();

    function highlight(row) {
        rows.forEach(item => item.classList.toggle("is-active", item === row));
        boxes.forEach(box => box.classList.toggle("is-active", box.hash === "#" + row.id));
    }
    boxes.forEach(box => {
        box.addEventListener("click", () => document.getElementById(box.hash.slice(1))?.focus());
    });
    rows.forEach(row => {
        row.addEventListener("focusin", () => highlight(row));
        row.addEventListener("mouseenter", () => highlight(row));
        const select = row.querySelector("select");
        const badge = row.querySelector("[data-status]");
        const savedStatus = badge.textContent.trim();
        const verify = row.querySelector("[data-verify] input");
        const empty = row.querySelector("[data-empty] input");
        const prediction = row.querySelector("[data-prediction]");
        const hasPrediction = select && prediction && [...select.options].some(option => option.value === prediction.dataset.prediction);
        const original = row.dataset.originalTaxon;
        const wasVerified = row.dataset.verified === "true";

        function updateRow() {
            const changed = select && select.value !== original;
            if (verify) {
                verify.closest("label").hidden = !select.value || (wasVerified && !changed);
            }
            if (empty && select) empty.closest("label").hidden = !!select.value;
            if (hasPrediction) prediction.hidden = select.value === prediction.dataset.prediction;
            if (changed || verify?.checked || empty?.checked) changes.add(row);
            else changes.delete(row);
            badge.textContent = !changes.has(row) ? savedStatus
                : empty?.checked ? "Confirm on save"
                : verify?.checked ? "Verify on save"
                : select?.value ? "Unverified" : "Needs a taxon";
            row.classList.toggle("has-changes", changes.has(row));
            if (counter) counter.textContent = changes.size ? changes.size + " changed" : "";
        }

        function onTaxonChange() {
            if (verify) verify.checked = false;
            if (empty) empty.checked = false;
            updateRow();
        }
        if (select && window.jQuery?.fn.select2) {
            window.jQuery(select).select2({width: "100%", placeholder: "Search taxa", allowClear: true})
                .on("select2:open", () => highlight(row))
                .on("change", onTaxonChange);
            const rendered = row.querySelector(".select2-selection__rendered");
            if (rendered) {
                rendered.setAttribute("aria-labelledby", select.id + "-label");
                rendered.closest(".select2-selection").setAttribute("aria-labelledby", select.id + "-label " + rendered.id);
            }
        } else {
            select?.addEventListener("change", onTaxonChange);
        }
        if (hasPrediction) prediction.addEventListener("click", () => {
            select.value = prediction.dataset.prediction;
            select.dispatchEvent(new Event("change", {bubbles: true}));
            verify?.focus();
        });
        row.addEventListener("change", updateRow);
        updateRow();
    });
    const initial = new URLSearchParams(new FormData(taxonForm)).toString();
    let submitting = false;
    taxonForm.addEventListener("submit", () => { submitting = true; });
    window.addEventListener("pageshow", () => { submitting = false; });
    window.addEventListener("beforeunload", event => {
        if (!submitting && new URLSearchParams(new FormData(taxonForm)).toString() !== initial) {
            event.preventDefault();
            event.returnValue = "";
        }
    });
}

const verificationForm = document.getElementById("taxon-verification-form");
const selectTaxonPage = document.getElementById("taxon-select-page");

if (verificationForm && selectTaxonPage) {
    const observations = Array.from(verificationForm.querySelectorAll(".js-verify-taxon-observation"));
    const status = document.getElementById("taxon-selected-count");
    const submit = verificationForm.querySelector("button[type=submit]");
    const clear = document.getElementById("taxon-clear-selection");
    selectTaxonPage.closest(".taxon-review-actions").hidden = observations.length === 0;
    selectTaxonPage.closest("label").hidden = false;
    clear.addEventListener("click", () => {
        observations.forEach(input => { input.checked = false; });
        updateVerificationSelection();
        selectTaxonPage.focus();
    });
    function updateVerificationSelection() {
        const selected = observations.filter(observation => observation.checked).length;
        status.textContent = selected ? `${selected} selected` : "";
        submit.disabled = submit.hidden = clear.hidden = selected === 0;
        observations.forEach(input => {
            const row = input.closest("[data-review-row]");
            row.classList.toggle("is-selected", input.checked);
            const box = row.closest("article").querySelector('[data-review-box="' + row.dataset.reviewRow + '"]');
            box?.classList.toggle("is-selected", input.checked);
        });
        selectTaxonPage.checked = selected > 0 && selected === observations.length;
        selectTaxonPage.indeterminate = selected > 0 && selected < observations.length;
    }
    selectTaxonPage.addEventListener("change", () => {
        observations.forEach(observation => { observation.checked = selectTaxonPage.checked; });
    });
    verificationForm.addEventListener("change", updateVerificationSelection);
    window.addEventListener("pageshow", updateVerificationSelection);
    updateVerificationSelection();
}
