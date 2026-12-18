const previewForm = document.getElementById("email-subject-preview");
const subjectTemplate = document.getElementById("id_subject_template");
const previewResult = document.getElementById("email-subject-result");
const exampleSubject = document.getElementById("email-subject-example");

previewForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(previewForm);
    data.set("subject_template", subjectTemplate.value);
    const submit = previewForm.querySelector("button");
    submit.disabled = true;
    previewResult.textContent = "Testing subject…";
    try {
        const response = await fetch(window.location.href, { method: "POST", body: data });
        const result = await response.json();
        if (data.get("subject_template") !== subjectTemplate.value || data.get("example_subject") !== exampleSubject.value) {
            previewResult.textContent = "Inputs changed. Test again to refresh the preview.";
            return;
        }
        if (!response.ok) {
            previewResult.textContent = result.error || "Could not load the preview.";
            return;
        }
        const fields = [
            ["Capture time", result.captured_at],
            ["Locality", result.locality],
            ["Taxon", result.taxon],
            ["Identity", result.identity],
        ];
        const list = document.createElement("dl");
        for (const [label, value] of fields) {
            const row = document.createElement("div");
            const term = document.createElement("dt");
            const description = document.createElement("dd");
            term.textContent = label;
            description.textContent = value || "Not supplied";
            row.append(term, description);
            list.append(row);
        }
        previewResult.replaceChildren(list);
    } catch {
        previewResult.textContent = "Could not load the preview.";
    } finally {
        submit.disabled = false;
    }
});

for (const input of [subjectTemplate, exampleSubject]) {
    input.addEventListener("input", () => {
        if (previewResult.textContent) previewResult.textContent = "Inputs changed. Test again to refresh the preview.";
    });
}
