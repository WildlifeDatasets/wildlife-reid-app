const bboxForm = document.getElementById("bbox-detection-form");
const bboxSubmit = bboxForm.querySelector('button[type="submit"]');
const unmatchedPolicy = document.getElementById("id_unmatched");
const deleteNotice = document.getElementById("bbox-delete-notice");
const noEligibleFiles = bboxSubmit.disabled;
const originalLabel = bboxSubmit.innerHTML;

if (unmatchedPolicy && deleteNotice) {
    const updateWarning = () => {
        deleteNotice.classList.toggle("is-danger", unmatchedPolicy.value === "delete");
    };
    unmatchedPolicy.addEventListener("change", updateWarning);
    updateWarning();
}

bboxForm.addEventListener("submit", () => {
    bboxSubmit.disabled = true;
    bboxSubmit.textContent = "Starting detection…";
});
window.addEventListener("pageshow", () => {
    bboxSubmit.disabled = noEligibleFiles;
    bboxSubmit.innerHTML = originalLabel;
});
