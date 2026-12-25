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
        const verify = row.querySelector("[data-verify]");
        const empty = row.querySelector("[data-empty]");
        const prediction = row.querySelector("[data-prediction]");
        const hasPrediction = select && prediction && [...select.options].some(option => option.value === prediction.dataset.prediction);
        const original = row.dataset.originalTaxon;
        const wasVerified = row.dataset.verified === "true";

        function updateRow() {
            const changed = select && select.value !== original;
            if (verify) {
                verify.hidden = (verify.dataset.independent === "yes" && (changed || verify.dataset.own === "yes")) ||
                    select.selectedOptions[0]?.text === "Nothing" || !select.value || (wasVerified && !changed) || select.selectedOptions[0]?.text === "Not Classified";
                verify.textContent = changed ? "Assign and verify" : "Verify and continue";
            }
            if (empty && select) empty.hidden = !!select.value;
            if (hasPrediction) prediction.hidden = select.value === prediction.dataset.prediction;
            if (changed) changes.add(row);
            else changes.delete(row);
            badge.textContent = !changes.has(row) ? savedStatus
                : select?.value ? "Unverified" : "Needs a taxon";
            row.classList.toggle("has-changes", changes.has(row));
            if (counter) counter.textContent = changes.size ? changes.size + " changed" : "";
        }

        function onTaxonChange() {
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
