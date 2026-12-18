const mediaSelectionForm = document.getElementById("media-selection-form");
const selectionCount = document.getElementById("media-selection-count");

if (mediaSelectionForm && selectionCount) {
    const allMatching = mediaSelectionForm.elements.select_all;
    const pageSelection = mediaSelectionForm.elements.select_all_the_page;
    const checkboxes = Array.from(mediaSelectionForm.querySelectorAll(".select-mediafile-checkbox"));
    const clearButtons = mediaSelectionForm.querySelectorAll(".js-clear-mediafile-selection");
    const selectionActions = mediaSelectionForm.querySelectorAll(
        '[name^="btnBulkProcessing"], [name="btnCreateSequence"], [name="btnDeleteMediafiles"], [name="btnAppendNote"], [name="btnReclassifyTaxa"]'
    );

    function updateSelection() {
        const selected = checkboxes.filter(checkbox => checkbox.checked);
        const hasSelection = allMatching.checked || selected.length > 0;
        pageSelection.checked = selected.length > 0;
        selectionCount.textContent = allMatching.checked
            ? "All editable media files in the current filter selected"
            : `${selected.length} selected on this page`;
        for (const action of selectionActions) {
            action.disabled = !hasSelection;
        }
        for (const button of clearButtons) {
            if (button.classList.contains("btn-link")) button.hidden = !hasSelection;
            else button.disabled = !hasSelection;
        }
    }

    function selectScope(scope) {
        allMatching.checked = scope === "filter";
        for (const checkbox of checkboxes) {
            checkbox.checked = scope !== "none";
        }
        updateSelection();
    }

    mediaSelectionForm.querySelector(".js-select-all-mediafiles").addEventListener("click", () => selectScope("filter"));
    mediaSelectionForm.querySelector(".js-select-page-mediafiles").addEventListener("click", () => selectScope("page"));
    for (const button of clearButtons) {
        button.addEventListener("click", () => {
            selectScope("none");
            if (button.hidden) mediaSelectionForm.querySelector(".media-actions .dropdown-toggle").focus();
        });
    }
    for (const checkbox of checkboxes) {
        checkbox.addEventListener("change", () => {
            allMatching.checked = false;
            updateSelection();
        });
    }

    mediaSelectionForm.querySelector(".js-delete-mediafiles").addEventListener("click", event => {
        const scope = allMatching.checked
            ? "all editable media files in the current filter"
            : "the selected media files";
        if (!window.confirm(`Permanently delete ${scope} and their observations?`)) event.preventDefault();
    });

    mediaSelectionForm.querySelector(".js-reclassify-mediafiles")?.addEventListener("click", event => {
        if (!allMatching.checked && !checkboxes.some(checkbox => checkbox.checked)) {
            event.preventDefault();
            window.alert("Select at least one media file to reclassify.");
            return;
        }
        if (!window.confirm("Reclassify existing bounding boxes in the selected images? This updates predicted taxa and confidence only. Select media files from one upload.")) {
            event.preventDefault();
        }
    });

    updateSelection();
    window.addEventListener("pageshow", updateSelection);
}
