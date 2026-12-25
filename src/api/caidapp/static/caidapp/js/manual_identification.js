(function () {
    const form = document.getElementById("manual-assignment-form");
    if (!form) return;
    const cards = Array.from(form.querySelectorAll(".manual-observation"));
    const boxes = Array.from(document.querySelectorAll(".manual-box"));
    const status = document.getElementById("manual-assignment-status");
    const selects = Array.from(form.querySelectorAll("select"));
    const checkboxes = Array.from(form.querySelectorAll(".manual-reference input"));
    const initialValues = new Map([...selects, ...checkboxes].map(field => [
        field, field.type === "checkbox" ? field.checked : field.value,
    ]));
    let submitting = false;
    function activate(id) {
        cards.forEach(card => card.classList.toggle("is-active", card.dataset.observation === id));
        boxes.forEach(box => box.classList.toggle("is-active", box.dataset.observation === id));
    }

    boxes.forEach(box => {
        box.addEventListener("click", () => {
            const card = document.getElementById(`assignment-${box.dataset.observation}`);
            card?.focus({preventScroll: true});
            activate(box.dataset.observation);
        });
    });
    cards.forEach(card => card.addEventListener("focusin", () => activate(card.dataset.observation)));

    function updateStatus() {
        if (!status) return;
        const assigned = selects.filter(select => select.value).length;
        status.textContent = assigned
            ? `${assigned} observation${assigned === 1 ? "" : "s"} ready to save.`
            : "Save to apply identities to the selected observations.";
    }

    // The creation form returns the identity and the precise observation form prefix.
    const url = new URL(window.location.href);
    const prefix = url.searchParams.get("select_observation_prefix");
    const createdId = url.searchParams.get("created_identity_id");
    if (createdId && prefix) {
        const select = selects.find(field => field.name === `${prefix}-identity`);
        if (select && Array.from(select.options).some(option => option.value === createdId)) {
            select.value = createdId;
            activate(select.closest(".manual-observation").dataset.observation);
            updateStatus();
        }
        url.searchParams.delete("created_identity_id");
        url.searchParams.delete("select_observation_prefix");
        window.history.replaceState({}, "", url.pathname + url.search + url.hash);
    } else {
        const active = cards.find(card => `#${card.id}` === url.hash)
            || cards.find(card => card.dataset.pending === "true");
        if (active) activate(active.dataset.observation);
        updateStatus();
    }

    for (const filter of form.querySelectorAll(".manual-identity-filter")) {
        const select = document.getElementById(filter.dataset.select);
        const status = filter.parentElement.querySelector(".manual-filter-status");
        const options = Array.from(select.options);
        filter.hidden = false;
        filter.addEventListener("input", () => {
            const query = filter.value.trim().toLocaleLowerCase();
            const selected = select.value;
            let matches = 0;
            const visible = options.filter(option => {
                if (!option.value) return true;
                const matchesQuery = option.textContent.toLocaleLowerCase().includes(query);
                if (matchesQuery) matches += 1;
                return matchesQuery || option.value === selected;
            });
            select.replaceChildren(...visible);
            select.value = selected;
            status.textContent = matches ? "" : "No matching identities.";
        });
    }

    form.addEventListener("change", updateStatus);
    form.addEventListener("submit", () => { submitting = true; });
    window.addEventListener("pageshow", () => { submitting = false; });
    window.addEventListener("beforeunload", event => {
        const unsaved = Array.from(initialValues).some(([field, initial]) => (
            initial !== (field.type === "checkbox" ? field.checked : field.value)
        ));
        if (!submitting && unsaved) {
            event.preventDefault();
            event.returnValue = "";
        }
    });
})();
