const taxonForm = document.getElementById("taxon-review-form");

if (taxonForm) {
    document.querySelectorAll(".taxon-review .manual-box").forEach(box => {
        box.addEventListener("click", () => document.getElementById(box.hash.slice(1))?.focus());
    });
    taxonForm.querySelectorAll("[data-taxon-search]").forEach(input => {
        const search = input.closest(".taxon-search");
        const select = document.getElementById(input.getAttribute("aria-controls"));
        const options = Array.from(select.options);
        const status = search.querySelector("[role=status]");
        search.hidden = false;
        input.addEventListener("input", () => {
            const terms = input.value.trim().toLocaleLowerCase().split(/\s+/);
            const currentValue = select.value;
            const matches = options.filter(option =>
                option.value && terms.every(term => option.textContent.toLocaleLowerCase().includes(term))
            );
            const matchingOptions = new Set(matches);
            select.replaceChildren(...options.filter(option =>
                !option.value || option.value === currentValue || matchingOptions.has(option)
            ));
            select.value = currentValue;
            status.textContent = matches.length ? "" : "No matching taxa";
        });
    });
    taxonForm.querySelectorAll("[data-prediction]").forEach(button => {
        const field = button.closest(".manual-field");
        const select = field.querySelector("select");
        if (!select || !Array.from(select.options).some(option => option.value === button.dataset.prediction)) return;
        button.hidden = false;
        button.addEventListener("click", () => {
            const search = field.querySelector("[data-taxon-search]");
            if (search?.value) {
                search.value = "";
                search.dispatchEvent(new Event("input"));
            }
            select.value = button.dataset.prediction;
            select.dispatchEvent(new Event("change", { bubbles: true }));
            select.focus();
        });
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
    selectTaxonPage.closest("label").hidden = observations.length === 0;
    function updateVerificationSelection() {
        const selected = observations.filter(observation => observation.checked).length;
        status.textContent = selected ? `${selected} selected` : "";
        submit.disabled = selected === 0;
        selectTaxonPage.checked = selected > 0 && selected === observations.length;
        selectTaxonPage.indeterminate = selected > 0 && selected < observations.length;
    }
    selectTaxonPage.addEventListener("change", () => {
        observations.forEach(observation => { observation.checked = selectTaxonPage.checked; });
    });
    verificationForm.addEventListener("change", updateVerificationSelection);
    updateVerificationSelection();
}
