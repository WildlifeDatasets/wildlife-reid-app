const previewForm = document.getElementById("email-subject-preview");
const subjectTemplate = document.getElementById("id_subject_template");
const previewResult = document.getElementById("email-subject-result");

previewForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(previewForm);
    data.set("subject_template", subjectTemplate.value);
    const submit = previewForm.querySelector("button");
    submit.disabled = true;
    previewResult.textContent = "";
    try {
        const response = await fetch(window.location.href, { method: "POST", body: data });
        const result = await response.json();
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
        previewResult.textContent = fields.filter(([, value]) => value).map(([label, value]) => label + " — " + value)
            .join(" · ");
    } catch {
        previewResult.textContent = "Could not load the preview.";
    } finally {
        submit.disabled = false;
    }
});
