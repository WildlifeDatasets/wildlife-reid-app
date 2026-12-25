const spreadsheetImportForm = document.getElementById("spreadsheet-import-form");
const spreadsheetImportButton = spreadsheetImportForm.querySelector('button[type="submit"]');
const spreadsheetImportStatus = document.getElementById("spreadsheet-submit-status");

spreadsheetImportForm.addEventListener("submit", () => {
    spreadsheetImportButton.disabled = true;
    spreadsheetImportStatus.textContent = "Submitting spreadsheet…";
});
window.addEventListener("pageshow", () => {
    spreadsheetImportButton.disabled = false;
    spreadsheetImportStatus.textContent = "";
});
