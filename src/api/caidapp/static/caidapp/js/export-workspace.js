const exportColumnsForm = document.getElementById("sequence-download-form");
const exportColumnInputs = Array.from(exportColumnsForm.querySelectorAll(".download-export-column"));
const exportMetadataButtons = exportColumnsForm.querySelectorAll("[data-export-metadata]");
const exportColumnCount = document.getElementById("export-column-count");
const exportColumnWarning = document.getElementById("export-column-warning");

function updateExportColumnCount() {
    const count = exportColumnInputs.filter(input => input.checked).length;
    exportColumnCount.textContent = `${count} column${count === 1 ? "" : "s"} selected`;
    exportColumnWarning.hidden = count > 0;
    for (const button of exportMetadataButtons) button.disabled = count === 0;
}
exportColumnsForm.addEventListener("change", updateExportColumnCount);
for (const button of exportColumnsForm.querySelectorAll("[data-export-columns]")) {
    button.addEventListener("click", () => {
        for (const input of exportColumnInputs) {
            input.checked = button.dataset.exportColumns === "all" ||
                (button.dataset.exportColumns === "defaults" && input.hasAttribute("data-default-column"));
        }
        updateExportColumnCount();
    });
}

const exportScheme = document.getElementById("downloadExportScheme");
const exportPathSchemas = JSON.parse(document.getElementById("export-path-schemas").textContent);
function updateExportPath() {
    const custom = exportScheme.value === "custom";
    document.getElementById("export-custom-template").hidden = !custom;
    document.getElementById("export-path-example").hidden = custom;
    document.getElementById("export-path-pattern").textContent =
        (exportPathSchemas[exportScheme.value] || "").replaceAll("{dotext}", "{.ext}");
}
exportScheme.addEventListener("change", updateExportPath);
updateExportPath();
updateExportColumnCount();
