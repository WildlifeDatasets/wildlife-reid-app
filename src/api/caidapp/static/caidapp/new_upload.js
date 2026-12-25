(function () {
    const form = document.getElementById("new-upload-form");
    if (!form) {
        return;
    }

    const uploadGuide = document.getElementById("upload-guide");
    uploadGuide.open = window.matchMedia("(min-width: 900px)").matches;
    const dropzone = document.getElementById("new-upload-dropzone");
    const fileInput = document.getElementById("id_upload_files");
    const relativePathsInput = document.getElementById("id_upload_relative_paths");
    const fileSummary = document.getElementById("new-upload-file-summary");
    const selectionNote = document.getElementById("new-upload-selection-note");
    const selectedFilesPanel = document.getElementById("new-upload-selected-files-panel");
    const selectedFilesBadge = document.getElementById("new-upload-selected-files-badge");
    const selectedFilesContainer = document.getElementById("new-upload-selected-files");
    const wizardSteps = Array.from(document.querySelectorAll(".upload-wizard-step"));
    const prevStepButton = document.getElementById("new-upload-prev");
    const nextStepButton = document.getElementById("new-upload-next");
    const submitButton = document.getElementById("new-upload-submit");
    const stepLabel = document.getElementById("new-upload-step-label");
    const pathSummary = document.getElementById("new-upload-path-summary");
    const spreadsheetSummary = document.getElementById("new-upload-spreadsheet-summary");
    const folderInput = document.getElementById("upload-folder");
    const errorBox = document.getElementById("upload-error");
    const selection = document.getElementById("upload-selection");
    const editFiles = document.getElementById("edit-files");
    const clearFiles = document.getElementById("clear-files");
    const steps = form.querySelectorAll(".upload-steps li");
    const spreadsheetColumns = document.getElementById("new-upload-spreadsheet-columns");
    const spreadsheetPathCheck = document.getElementById("new-upload-spreadsheet-path-check");
    const spreadsheetButton = document.getElementById("new-upload-spreadsheet-button");
    const pathAdjustmentButton = document.getElementById("new-upload-path-adjustment-button");
    const pathAdjustmentBadge = document.getElementById("new-upload-path-adjustment-badge");
    const pathAdjustmentPanel = document.getElementById("new-upload-path-adjustment-panel");
    const columnMapperButton = document.getElementById("new-upload-column-mapper-button");
    const columnMapperBadge = document.getElementById("new-upload-column-mapper-badge");
    const columnMapperPanel = document.getElementById("new-upload-column-mapper-panel");
    const pathHintMedia = document.getElementById("new-upload-path-hint-media");
    const pathHintSpreadsheet = document.getElementById("new-upload-path-hint-spreadsheet");
    const pathHintCommon = document.getElementById("new-upload-path-hint-common");
    const pathHintSuggestion = document.getElementById("new-upload-path-hint-suggestion");
    const applyPathAdjustmentButton = document.getElementById("new-upload-apply-path-adjustment");
    const clearPathAdjustmentButton = document.getElementById("new-upload-clear-path-adjustment");
    const directoryBadge = document.getElementById("new-upload-directory-badge");
    const directoryStructure = document.getElementById("id_directory_structure");
    const directoryMappingInput = document.getElementById("id_directory_mapping");
    const pathRegexInput = document.getElementById("id_path_regex");
    const spreadsheetColumnMappingInput = document.getElementById("id_spreadsheet_column_mapping");
    const spreadsheetPathAdjustmentInput = document.getElementById("id_spreadsheet_path_adjustment");
    const pathBasicPanel = document.getElementById("new-upload-path-basic");
    const pathMapper = document.getElementById("new-upload-path-mapper");
    const advancedRegexInput = document.getElementById("new-upload-path-regex");
    const advancedDirectoryPanel = document.getElementById("upload-directory-advanced");
    const regexChatGptLink = document.getElementById("new-upload-regex-chatgpt-link");
    const columnMapper = document.getElementById("new-upload-column-mapper");
    const progress = document.getElementById("new-upload-progress");
    const phase = document.getElementById("upload-phase");
    const progressBar = progress.querySelector(".progress-bar");
    const localityInput = document.getElementById("id_locality_at_upload");
    const localitySuggestions = document.getElementById("new-upload-locality-suggestions");
    const checkedAtInput = document.getElementById("id_locality_check_at");
    const uploadTargetInputs = Array.from(document.querySelectorAll('input[name="upload_target"]'));
    const containsIdentitiesInput = document.getElementById("id_contains_identities");
    const identifiedDatasetOption = document.getElementById("new-upload-identified-dataset-option");
    const localityWarning = document.getElementById("new-upload-locality-warning");
    const localities = JSON.parse(form.dataset.localities || "[]");
    const maxUploadFiles = Number.parseInt(form.dataset.maxFiles || "", 10);
    const mediaSuffixes = new Set(form.dataset.mediaSuffixes.split(","));
    let isUploading = false;
    let currentStep = 0;
    let selectedEntries = [];
    let currentMediaPaths = [];
    let currentSpreadsheetPreview = null;
    let readingFiles = false;
    let readFailed = false;
    let zipDefaults = null;
    let pathAdjustmentConfig = {remove_prefix: "", add_prefix: ""};
    let pendingPathAdjustmentConfig = {remove_prefix: "", add_prefix: ""};
    const zipContents = new WeakMap();
    const filePageSize = 8;
    const pathRoles = [
        ["", "Ignore"],
        ["locality", "Locality"],
        ["taxon", "Taxon"],
        ["identity", "Identity"],
        ["check_date", "Check date"],
    ];
    const columnRoles = [
        ["", "Ignore"],
        ["original_path", "Media path"],
        ["taxon", "Taxon"],
        ["identity", "Identity"],
        ["code", "Identity code"],
        ["juv_code", "Juv. code"],
        ["locality_name", "Locality"],
        ["datetime", "Datetime"],
        ["latitude", "Latitude"],
        ["longitude", "Longitude"],
    ];
    const roleRegexByName = {
        check_date: "(?P<check_date>\\d{4}-?\\d{2}-?\\d{2})",
        locality: "(?P<locality>[^/]+)",
        taxon: "(?P<taxon>[^/]+)",
        identity: "(?P<identity>[^/]+)",
    };
    const identityLastDirectoryRegex = "^(?:.*/)?(?P<identity>[^/]+)/[^/]+$";
    const normalizedSpreadsheetFilename = "mediafile.post_update.csv";

    function getSelectedUploadTarget() {
        if (!uploadTargetInputs.length) {
            return null;
        }
        const checkedRadio = uploadTargetInputs.find((input) => input.type === "radio" && input.checked);
        if (checkedRadio) {
            return checkedRadio.value;
        }
        const hiddenInput = uploadTargetInputs.find((input) => input.type === "hidden");
        return hiddenInput ? hiddenInput.value : null;
    }

    function showPanel(id) {
        const element = document.getElementById(id);
        if (!element) {
            return;
        }
        if (window.bootstrap) {
            bootstrap.Collapse.getOrCreateInstance(element, {toggle: false}).show();
        } else {
            element.classList.add("show");
        }
    }

    function setSummaryText(element, text) {
        element.textContent = text;
        element.classList.toggle("d-none", !text);
    }

    function isFileLimitExceeded() {
        return Number.isFinite(maxUploadFiles) && maxUploadFiles > 0 && selectedEntries.length > maxUploadFiles;
    }

    function selectionIssue() {
        if (isFileLimitExceeded()) {
            return `The limit is ${maxUploadFiles.toLocaleString()} files. Use a ZIP archive or split the selection into smaller batches.`;
        }
        let archives = 0;
        let spreadsheets = 0;
        let mediaCount = 0;
        let auxiliaryFile = null;
        for (const {file} of selectedEntries) {
            if (fileSuffix(file.name) === ".xls") {
                return "XLS spreadsheets are no longer supported. Please convert them to XLSX or CSV.";
            }
            if (isSpreadsheet(file)) {
                spreadsheets += 1;
                if (spreadsheets > 1) return "Keep one CSV or XLSX spreadsheet per upload.";
            } else if (isZip(file)) {
                archives += 1;
            } else if (isMediaPath(file.name)) {
                mediaCount += 1;
            } else {
                auxiliaryFile ||= file;
            }
        }
        const payloadCount = selectedEntries.length - spreadsheets;
        if (archives > 1) return "Choose only one ZIP archive per upload.";
        if (archives && payloadCount > 1) {
            return "Upload a ZIP archive or individual media files. Choose one of these options.";
        }
        if (!archives && !mediaCount && auxiliaryFile) {
            return `Unsupported file type: ${auxiliaryFile.name}. Include at least one media file with auxiliary files.`;
        }
        if (spreadsheets && !payloadCount) {
            return "Upload must contain a ZIP archive or at least one media file.";
        }
        return "";
    }

    function formatSize(bytes) {
        const unit = Math.min(4, Math.floor(Math.log2(Math.max(1, bytes)) / 10));
        const amount = (bytes / (1024 ** unit)).toLocaleString(undefined, {maximumFractionDigits: 1});
        return amount + " " + ["B", "KiB", "MiB", "GiB", "TiB"][unit];
    }

    function summarizeFiles(files) {
        const details = document.getElementById("selection-details");
        details.replaceChildren();
        const addRow = (label, value) => {
            const row = document.createElement("div");
            const name = document.createElement("dt");
            const count = document.createElement("dd");
            name.textContent = label;
            count.textContent = value;
            row.append(name, count);
            details.appendChild(row);
        };
        const sheets = files.filter(isSpreadsheet);
        const archives = files.filter(isZip);
        const other = files.length - archives.length - sheets.length;
        if (other) addRow("Individual files", other.toLocaleString());
        if (archives.length) addRow("ZIP archives", archives.length);
        if (sheets.length) addRow("Spreadsheets", sheets.length);
        addRow("Total size", formatSize(files.reduce((sum, file) => sum + file.size, 0)));
    }

    function updateWizardUi() {
        wizardSteps.forEach((step, index) => {
            step.classList.toggle("is-active", index === currentStep);
            const marker = steps[index];
            marker.classList.toggle("complete", index < currentStep);
            marker.querySelector("span").textContent = index < currentStep ? "✓" : index + 1;
            if (index === currentStep) marker.setAttribute("aria-current", "step");
            else marker.removeAttribute("aria-current");
        });
        const review = currentStep === wizardSteps.length - 1;
        const hasFiles = selectedEntries.length > 0;
        dropzone.classList.toggle("has-files", hasFiles);
        uploadGuide.hidden = hasFiles;
        selection.hidden = !hasFiles;
        editFiles.hidden = !review;
        clearFiles.hidden = currentStep !== 0;
        clearFiles.disabled = folderInput.disabled = fileInput.disabled = readingFiles;
        prevStepButton.hidden = currentStep === 0;
        prevStepButton.disabled = editFiles.disabled = isUploading;
        nextStepButton.classList.toggle("d-none", review);
        const selectionBlocked = !hasFiles || readingFiles || readFailed || Boolean(selectionIssue());
        nextStepButton.disabled = selectionBlocked;
        nextStepButton.querySelector("span").textContent = readingFiles ? "Reading files…" : currentStep === 0 ? "Set up upload" : "Review upload";
        submitButton.classList.toggle("d-none", !review);
        submitButton.disabled = !review || isUploading || selectionBlocked;
        submitButton.querySelector("span").textContent = isUploading ? "Uploading…" : "Upload media";
        stepLabel.textContent = `Step ${currentStep + 1} of ${wizardSteps.length}`;
        if (review) {
            const identify = getSelectedUploadTarget() === "identification";
            let target = identify ? "Individual identification" : "Taxon classification";
            if (identify && containsIdentitiesInput.checked) target += " · Representative media files";
            document.getElementById("review-target").textContent = target;
            document.getElementById("review-ocr").textContent = form.elements.read_timestamp_ocr.checked ? "Yes" : "No";
            for (const [id, value] of [["review-locality", localityInput.value.trim()], ["review-date", checkedAtInput.value]]) {
                const field = document.getElementById(id);
                field.parentElement.hidden = !value;
                field.textContent = value;
            }
        }
    }

    function goToStep(index) {
        if (isUploading) return;
        errorBox.hidden = true;
        currentStep = index;
        updateWizardUi();
        wizardSteps[index].querySelector("h2").focus({preventScroll: true});
        window.scrollTo({top: 0, behavior: "instant"});
    }

    function showError(message) {
        errorBox.textContent = message;
        errorBox.hidden = false;
        errorBox.focus();
    }

    function buildSelectedEntryKey(file, relativePath) {
        return [
            relativePath || file.name,
            file.name,
            file.size,
            file.lastModified,
        ].join("::");
    }

    function createSelectedEntry(file, relativePath) {
        const resolvedRelativePath = relativePath || file.webkitRelativePath || file.name;
        return {
            key: buildSelectedEntryKey(file, resolvedRelativePath),
            file: file,
            filename: file.name,
            relative_path: resolvedRelativePath,
        };
    }

    function syncSelectedEntriesToInput() {
        const transfer = new DataTransfer();
        for (const entry of selectedEntries) {
            transfer.items.add(entry.file);
        }
        fileInput.files = transfer.files;
    }

    function renderSelectedFiles() {
        selectedFilesContainer.replaceChildren();
        selectedFilesPanel.hidden = !selectedEntries.length;
        selectedFilesBadge.textContent = selectedEntries.length.toLocaleString();
        if (!selectedEntries.length) {
            selectedFilesPanel.open = false;
            delete selectedFilesContainer.dataset.page;
            return;
        }

        const isArchiveOrSpreadsheet = ({file}) => isZip(file) || isSpreadsheet(file);
        const entries = [
            ...selectedEntries.filter(isArchiveOrSpreadsheet),
            ...selectedEntries.filter(entry => !isArchiveOrSpreadsheet(entry)),
        ];
        renderFilePages(selectedFilesContainer, entries, fileRow, "upload-file-list d-flex flex-column gap-2");
    }

    function renderFilePages(container, entries, renderRow, listClass = "") {
        const list = document.createElement("ul");
        list.className = listClass;
        container.appendChild(list);
        const lastPage = Math.max(0, Math.ceil(entries.length / filePageSize) - 1);
        let page = Math.min(Number(container.dataset.page) || 0, lastPage);
        container.dataset.page = String(page);
        const drawRows = () => {
            const start = page * filePageSize;
            list.replaceChildren(...entries.slice(start, start + filePageSize).map(renderRow));
        };
        drawRows();
        if (!lastPage) return;

        const controls = document.createElement("div");
        controls.className = "upload-file-pages";
        const previous = document.createElement("button");
        const next = document.createElement("button");
        const range = document.createElement("span");
        range.className = "small text-muted";
        range.setAttribute("aria-live", "polite");
        const updateControls = () => {
            previous.disabled = page === 0;
            next.disabled = page === lastPage;
            const start = page * filePageSize;
            range.textContent = `${start + 1}–${Math.min(start + filePageSize, entries.length)} of ${entries.length.toLocaleString()}`;
        };
        for (const [button, label, direction] of [[previous, "Previous files", -1], [next, "Next files", 1]]) {
            button.type = "button";
            button.className = "edit-files";
            button.textContent = label;
            button.addEventListener("click", () => {
                page += direction;
                container.dataset.page = String(page);
                drawRows();
                updateControls();
            });
        }
        updateControls();
        controls.append(previous, range, next);
        container.appendChild(controls);
    }

    function zipContentsRow(file) {
        const contents = document.createElement("details");
        contents.className = "upload-zip-contents";
        const summary = document.createElement("summary");
        const paths = zipContents.get(file);
        summary.textContent = paths
            ? `ZIP contents (${paths.length.toLocaleString()} ${paths.length === 1 ? "file" : "files"})`
            : "ZIP contents";
        contents.appendChild(summary);
        contents.addEventListener("toggle", function showPreview() {
            if (!contents.open) return;
            contents.removeEventListener("toggle", showPreview);
            if (paths?.length) {
                const list = document.createElement("div");
                renderFilePages(list, paths, path => {
                    const item = document.createElement("li");
                    item.textContent = path;
                    return item;
                });
                contents.appendChild(list);
            } else {
                const description = document.createElement("p");
                description.textContent = paths ? "This ZIP has no files." : "The browser could not preview this ZIP.";
                contents.appendChild(description);
            }
        });
        return contents;
    }

    function fileRow(entry) {
        const row = document.createElement("li");
        row.className = "d-flex align-items-start justify-content-between gap-2 border rounded p-2 bg-body-tertiary";

        const info = document.createElement("div");
        info.className = "small";

        const title = document.createElement("div");
        title.className = "fw-semibold";
        title.textContent = entry.filename;
        const size = document.createElement("span");
        size.className = "text-muted fw-normal ms-2";
        size.textContent = formatSize(entry.file.size);
        title.appendChild(size);
        info.appendChild(title);

        if (entry.relative_path && entry.relative_path !== entry.filename) {
            const detail = document.createElement("div");
            detail.className = "text-muted";
            detail.textContent = entry.relative_path;
            info.appendChild(detail);
        }
        if (isZip(entry.file) && zipContents.has(entry.file)) {
            info.appendChild(zipContentsRow(entry.file));
        }

        const removeButton = document.createElement("button");
        removeButton.type = "button";
        removeButton.className = "btn-close";
        removeButton.setAttribute("aria-label", `Remove ${entry.filename}`);
        removeButton.addEventListener("click", async function () {
            if (readingFiles) return;
            selectedEntries = selectedEntries.filter((item) => item.key !== entry.key);
            syncSelectedEntriesToInput();
            await updateFileSummary();
        });

        row.appendChild(info);
        row.appendChild(removeButton);
        return row;
    }

    function mergeSelectedEntries(entries) {
        const files = entries.filter(({file}) => !/^~\$.*\.xls[xm]?$/i.test(file.name));
        const ignored = entries.length - files.length;
        selectionNote.hidden = !ignored;
        selectionNote.textContent = ignored === 1
            ? "Skipped 1 temporary Office file."
            : `Skipped ${ignored.toLocaleString()} temporary Office files.`;
        const seenKeys = new Set(selectedEntries.map((entry) => entry.key));
        for (const entry of files) {
            if (seenKeys.has(entry.key)) {
                continue;
            }
            seenKeys.add(entry.key);
            selectedEntries.push(entry);
        }
        syncSelectedEntriesToInput();
    }

    function setInfoText(element, text, className) {
        element.textContent = text;
        element.className = `small mt-2 ${className || ""}`.trim();
        element.classList.toggle("d-none", !text);
    }

    function setInfoLines(element, lines, className) {
        const normalizedLines = Array.isArray(lines)
            ? lines.filter((line) => Boolean(line))
            : (lines ? [lines] : []);
        element.replaceChildren();
        element.className = `small mt-2 ${className || ""}`.trim();
        element.classList.toggle("d-none", normalizedLines.length === 0);
        for (const line of normalizedLines) {
            const row = document.createElement("div");
            row.textContent = line;
            element.appendChild(row);
        }
    }

    function setPanelExpanded(panel, button, badge, expanded, expandedLabel, collapsedLabel, expandedBadgeClass, collapsedBadgeClass) {
        if (!panel) {
            return;
        }
        if (window.bootstrap) {
            bootstrap.Collapse.getOrCreateInstance(panel, {toggle: false})[expanded ? "show" : "hide"]();
        } else {
            panel.classList.toggle("show", expanded);
        }
        if (button) {
            button.setAttribute("aria-expanded", expanded ? "true" : "false");
        }
        if (badge) {
            badge.textContent = expanded ? expandedLabel : collapsedLabel;
            badge.className = expanded ? expandedBadgeClass : collapsedBadgeClass;
        }
    }

    function setPathAdjustmentExpanded(expanded) {
        setPanelExpanded(
            pathAdjustmentPanel,
            pathAdjustmentButton,
            pathAdjustmentBadge,
            expanded,
            "open",
            "review",
            "badge text-bg-primary",
            "badge text-bg-warning",
        );
    }

    function setColumnMapperExpanded(expanded) {
        setPanelExpanded(
            columnMapperPanel,
            columnMapperButton,
            columnMapperBadge,
            expanded,
            "open",
            "hidden",
            "badge text-bg-primary",
            "badge text-bg-secondary",
        );
    }

    function updatePathAdjustmentHint(example) {
        if (!pathAdjustmentButton || !pathHintMedia || !pathHintSpreadsheet || !pathHintCommon || !pathHintSuggestion) {
            return;
        }
        if (!example) {
            pathAdjustmentButton.classList.add("d-none");
            setPathAdjustmentExpanded(false);
            pathHintMedia.textContent = "";
            pathHintSpreadsheet.textContent = "";
            pathHintCommon.textContent = "";
            pathHintSuggestion.textContent = "";
            pendingPathAdjustmentConfig = {remove_prefix: "", add_prefix: ""};
            if (applyPathAdjustmentButton) {
                applyPathAdjustmentButton.classList.add("d-none");
            }
            if (clearPathAdjustmentButton) {
                clearPathAdjustmentButton.classList.toggle(
                    "d-none",
                    !pathAdjustmentConfig.remove_prefix && !pathAdjustmentConfig.add_prefix,
                );
            }
            return;
        }

        pathAdjustmentButton.classList.remove("d-none");
        pathHintMedia.textContent = example.mediaPath;
        pathHintSpreadsheet.textContent = example.spreadsheetPath;
        pathHintCommon.textContent = example.commonSuffix;
        pathHintSuggestion.textContent = example.suggestion;
        pendingPathAdjustmentConfig = {
            remove_prefix: example.removePrefix || "",
            add_prefix: example.addPrefix || "",
        };
        const pendingMatchesApplied =
            pendingPathAdjustmentConfig.remove_prefix === pathAdjustmentConfig.remove_prefix
            && pendingPathAdjustmentConfig.add_prefix === pathAdjustmentConfig.add_prefix;
        if (applyPathAdjustmentButton) {
            applyPathAdjustmentButton.classList.toggle("d-none", pendingMatchesApplied);
        }
        if (clearPathAdjustmentButton) {
            clearPathAdjustmentButton.classList.toggle(
                "d-none",
                !pathAdjustmentConfig.remove_prefix && !pathAdjustmentConfig.add_prefix,
            );
        }
        setPathAdjustmentExpanded(true);
    }

    function syncSpreadsheetPathAdjustmentInput() {
        if (spreadsheetPathAdjustmentInput) {
            spreadsheetPathAdjustmentInput.value = JSON.stringify(pathAdjustmentConfig);
        }
        if (clearPathAdjustmentButton) {
            clearPathAdjustmentButton.classList.toggle(
                "d-none",
                !pathAdjustmentConfig.remove_prefix && !pathAdjustmentConfig.add_prefix,
            );
        }
    }

    function adjustSpreadsheetPath(path) {
        let adjustedPath = String(path || "");
        const removePrefix = String(pathAdjustmentConfig.remove_prefix || "").replaceAll("\\", "/").trim();
        const addPrefix = String(pathAdjustmentConfig.add_prefix || "").replaceAll("\\", "/").trim();
        if (removePrefix) {
            const normalizedRemovePrefix = removePrefix.replace(/^\/+|\/+$/g, "");
            if (adjustedPath === normalizedRemovePrefix) {
                adjustedPath = "";
            } else if (adjustedPath.startsWith(`${normalizedRemovePrefix}/`)) {
                adjustedPath = adjustedPath.slice(normalizedRemovePrefix.length + 1);
            }
        }
        if (addPrefix) {
            const normalizedAddPrefix = addPrefix.replace(/^\/+|\/+$/g, "");
            adjustedPath = adjustedPath ? `${normalizedAddPrefix}/${adjustedPath}` : normalizedAddPrefix;
        }
        return adjustedPath;
    }

    function findSharedSuffixExample(mediaPaths, spreadsheetPaths) {
        for (const spreadsheetPath of spreadsheetPaths) {
            for (const mediaPath of mediaPaths) {
                if (mediaPath === spreadsheetPath) {
                    continue;
                }
                if (mediaPath.endsWith(`/${spreadsheetPath}`)) {
                    const prefixToAdd = mediaPath.slice(0, -(spreadsheetPath.length + 1));
                    return {
                        mediaPath: mediaPath,
                        spreadsheetPath: spreadsheetPath,
                        commonSuffix: spreadsheetPath,
                        removePrefix: "",
                        addPrefix: prefixToAdd ? `${prefixToAdd}/` : "",
                        suggestion: prefixToAdd
                            ? `Try prefixing spreadsheet paths with "${prefixToAdd}/".`
                            : "Spreadsheet paths likely need an additional leading directory.",
                    };
                }
                if (spreadsheetPath.endsWith(`/${mediaPath}`)) {
                    const prefixToRemove = spreadsheetPath.slice(0, -(mediaPath.length + 1));
                    return {
                        mediaPath: mediaPath,
                        spreadsheetPath: spreadsheetPath,
                        commonSuffix: mediaPath,
                        removePrefix: prefixToRemove ? `${prefixToRemove}/` : "",
                        addPrefix: "",
                        suggestion: prefixToRemove
                            ? `Try removing the leading prefix "${prefixToRemove}/" from spreadsheet paths.`
                            : "Spreadsheet paths likely contain an extra leading directory.",
                    };
                }
            }
        }
        return null;
    }

    function renderSpreadsheetPathCheck(summary) {
        spreadsheetPathCheck.replaceChildren();
        spreadsheetPathCheck.className = "small mt-2";
        spreadsheetPathCheck.classList.toggle("d-none", !summary || !summary.lines.length);
        if (!summary || !summary.lines.length) {
            return;
        }

        for (const line of summary.lines) {
            const row = document.createElement("div");
            row.className = line.className || "";

            if (line.icon) {
                const icon = document.createElement("i");
                icon.className = `${line.icon} me-1`;
                row.appendChild(icon);
            }

            const text = document.createElement("span");
            text.textContent = line.text;
            row.appendChild(text);

            if (line.actionLabel && line.actionHandler) {
                const button = document.createElement("button");
                button.type = "button";
                button.className = "btn btn-link btn-sm p-0 ms-2 align-baseline";
                button.textContent = line.actionLabel;
                button.addEventListener("click", line.actionHandler);
                row.appendChild(button);
            }

            spreadsheetPathCheck.appendChild(row);
        }
    }

    function preventBrowserDropNavigation(event) {
        event.preventDefault();
        event.stopPropagation();
        if (event.dataTransfer) {
            event.dataTransfer.dropEffect = "copy";
        }
    }

    function fileSuffix(filename) {
        const basename = filename.split("/").at(-1);
        const index = basename.lastIndexOf(".");
        return index > 0 ? basename.slice(index).toLowerCase() : "";
    }

    function isSpreadsheet(file) {
        return [".csv", ".xlsx"].includes(fileSuffix(file.name));
    }

    function isZip(file) {
        return fileSuffix(file.name) === ".zip";
    }

    function isMediaPath(path) {
        return mediaSuffixes.has(fileSuffix(path));
    }

    function decodeZipFilename(bytes) {
        return new TextDecoder("utf-8").decode(bytes);
    }

    function findEndOfCentralDirectory(bytes) {
        for (let index = bytes.length - 22; index >= 0; index -= 1) {
            if (
                bytes[index] === 0x50 &&
                bytes[index + 1] === 0x4b &&
                bytes[index + 2] === 0x05 &&
                bytes[index + 3] === 0x06
            ) {
                return index;
            }
        }
        return -1;
    }

    async function listZipFilenames(file) {
        const tailSize = Math.min(file.size, 65557);
        const tailOffset = file.size - tailSize;
        const tailBytes = new Uint8Array(await file.slice(tailOffset).arrayBuffer());
        const eocdIndex = findEndOfCentralDirectory(tailBytes);
        if (eocdIndex < 0) {
            throw new Error("File is not a ZIP archive.");
        }

        const view = new DataView(tailBytes.buffer);
        const entryCount = view.getUint16(eocdIndex + 10, true);
        const centralDirectorySize = view.getUint32(eocdIndex + 12, true);
        const centralDirectoryOffset = view.getUint32(eocdIndex + 16, true);
        if (centralDirectorySize === 0xffffffff || centralDirectoryOffset === 0xffffffff ||
                centralDirectoryOffset + centralDirectorySize > tailOffset + eocdIndex) {
            return null;
        }
        const centralDirectoryBytes = new Uint8Array(
            await file.slice(centralDirectoryOffset, centralDirectoryOffset + centralDirectorySize).arrayBuffer()
        );
        const centralView = new DataView(centralDirectoryBytes.buffer);
        const filenames = [];
        let offset = 0;

        while (offset + 46 <= centralDirectoryBytes.length) {
            const signature = centralView.getUint32(offset, true);
            if (signature !== 0x02014b50) {
                break;
            }
            const filenameLength = centralView.getUint16(offset + 28, true);
            const extraLength = centralView.getUint16(offset + 30, true);
            const commentLength = centralView.getUint16(offset + 32, true);
            const filenameStart = offset + 46;
            const filenameEnd = filenameStart + filenameLength;
            const name = decodeZipFilename(centralDirectoryBytes.subarray(filenameStart, filenameEnd));
            if (name && !name.endsWith("/")) filenames.push(name);
            offset = filenameEnd + extraLength + commentLength;
        }

        // Defer content validation to the server if this preview could not read the entire directory.
        return filenames.length >= entryCount ? filenames : null;
    }

    function parseZipMetadata(filename) {
        if (fileSuffix(filename) !== ".zip") {
            return null;
        }
        const stem = filename.replace(/\.zip$/i, "");
        const datePattern = "(\\d{4}-?\\d{2}-?\\d{2})";
        const first = stem.match(new RegExp(`^${datePattern}[_ ](.+)$`));
        const second = stem.match(new RegExp(`^(.+?)[_ ]${datePattern}$`));
        const match = first || second;
        if (!match) {
            return null;
        }
        const date = first ? match[1] : match[2];
        const locality = first ? match[2] : match[1];
        return {
            locality: locality,
            date: date.length === 8 ? `${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6, 8)}` : date,
        };
    }

    function parseCsvHeader(text) {
        const firstLine = text.split(/\r?\n/)[0] || "";
        return firstLine
            .split(",")
            .map((column) => column.trim().replace(/^"|"$/g, ""))
            .filter(Boolean);
    }

    function parseXlsxHeader(arrayBuffer) {
        if (!window.XLSX) {
            return [];
        }
        const workbook = window.XLSX.read(arrayBuffer, {type: "array"});
        const firstSheetName = workbook.SheetNames[0];
        if (!firstSheetName) {
            return [];
        }
        const worksheet = workbook.Sheets[firstSheetName];
        const rows = window.XLSX.utils.sheet_to_json(worksheet, {header: 1, raw: false});
        const firstRow = rows[0] || [];
        return firstRow.map((column) => String(column).trim()).filter(Boolean);
    }

    async function readSpreadsheetColumnsFromFile(file) {
        const suffix = fileSuffix(file.name);
        if (suffix === ".csv") {
            const text = await file.text();
            const columns = parseCsvHeader(text);
            const rows = columns.length ? text.split(/\r?\n/).slice(1).filter(Boolean).map((line) => {
                const values = line.split(",").map((value) => value.trim().replace(/^"|"$/g, ""));
                return Object.fromEntries(columns.map((column, index) => [column, values[index] || ""]));
            }) : [];
            return {columns: columns, rows: rows};
        }
        if (suffix === ".xlsx") {
            const buffer = await file.arrayBuffer();
            const columns = parseXlsxHeader(buffer);
            const workbook = window.XLSX.read(buffer, {type: "array"});
            const firstSheetName = workbook.SheetNames[0];
            const worksheet = firstSheetName ? workbook.Sheets[firstSheetName] : null;
            const rows = worksheet ? window.XLSX.utils.sheet_to_json(worksheet, {defval: ""}) : [];
            return {columns: columns, rows: rows};
        }
        return {columns: [], rows: []};
    }

    function describeSpreadsheetColumns(columns, spreadsheetLabel) {
        if (!columns.length) {
            return `${spreadsheetLabel} was detected, but no header row was recognized.`;
        }
        return `${spreadsheetLabel} was detected and is ready for mapping.`;
    }

    function guessColumnRole(column) {
        const normalized = column.trim().toLowerCase().replaceAll(" ", "_");
        const aliases = {
            "original_path": "original_path",
            "original_path": "original_path",
            "mediafile": "original_path",
            "media_file": "original_path",
            "taxon": "taxon",
            "category": "taxon",
            "unique_name": "identity",
            "identity": "identity",
            "code": "code",
            "juv_code": "juv_code",
            "locality_name": "locality_name",
            "location_name": "locality_name",
            "datetime": "datetime",
            "date": "datetime",
            "lat": "latitude",
            "latitude": "latitude",
            "lon": "longitude",
            "longitude": "longitude",
        };
        return aliases[normalized] || "";
    }

    function createColumnRoleSelect(column) {
        const select = document.createElement("select");
        select.className = "form-select form-select-sm new-upload-column-role";
        select.dataset.column = column;
        const guessedRole = guessColumnRole(column);
        for (const role of columnRoles) {
            const option = document.createElement("option");
            option.value = role[0];
            option.textContent = role[1];
            if (role[0] === guessedRole) {
                option.selected = true;
            }
            select.appendChild(option);
        }
        select.addEventListener("change", updateColumnMappingFromUi);
        return select;
    }

    function renderColumnMapper(columns) {
        columnMapper.innerHTML = "";
        if (!columns.length) {
            spreadsheetColumnMappingInput.value = "";
            renderSpreadsheetPathCheck(null);
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(false);
            return;
        }
        const wrapper = document.createElement("div");
        wrapper.className = "d-flex flex-wrap gap-2 align-items-end";
        for (const column of columns) {
            const item = document.createElement("div");
            item.className = "border rounded p-2 bg-body-tertiary";
            const label = document.createElement("div");
            label.className = "small text-muted mb-1";
            label.textContent = column;
            item.appendChild(label);
            const select = createColumnRoleSelect(column);
            select.setAttribute("aria-label", `Map column ${column}`);
            item.appendChild(select);
            wrapper.appendChild(item);
        }
        columnMapper.appendChild(wrapper);
        updateColumnMappingFromUi();
    }

    function updateColumnMappingFromUi() {
        const selects = Array.from(document.querySelectorAll(".new-upload-column-role"));
        const mapping = {};
        for (const select of selects) {
            if (select.value) {
                mapping[select.value] = select.dataset.column;
            }
        }
        spreadsheetColumnMappingInput.value = JSON.stringify(mapping);
        updateSpreadsheetPathCheck(mapping);
    }

    function normalizePathForCompare(path) {
        return String(path || "")
            .replaceAll("\\", "/")
            .replace(/^\.?\//, "")
            .replace(/^\/+|\/+$/g, "")
            .trim()
            .toLowerCase();
    }

    function updateSpreadsheetPathCheck(mapping) {
        if (!currentSpreadsheetPreview || !currentSpreadsheetPreview.rows.length || !currentMediaPaths.length) {
            renderSpreadsheetPathCheck(null);
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(false);
            return;
        }

        const originalPathColumn = mapping.original_path;
        if (!originalPathColumn) {
            renderSpreadsheetPathCheck({
                lines: [
                    {
                        text: "Assign a spreadsheet column to Media path to verify whether spreadsheet paths match uploaded files.",
                        className: "text-muted",
                    },
                ],
            });
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(true);
            return;
        }

        const spreadsheetPaths = currentSpreadsheetPreview.rows
            .map((row) => normalizePathForCompare(adjustSpreadsheetPath(row[originalPathColumn])))
            .filter(Boolean);

        if (!spreadsheetPaths.length) {
            renderSpreadsheetPathCheck({
                lines: [
                    {
                        text: `Column "${originalPathColumn}" is mapped to Media path, but it does not contain any readable paths.`,
                        className: "upload-pathcheck-warning",
                    },
                ],
            });
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(true);
            return;
        }

        const uniqueSpreadsheetPaths = [...new Set(spreadsheetPaths)];
        const uniqueMediaPaths = [...new Set(currentMediaPaths.map(normalizePathForCompare).filter(Boolean))];
        const mediaPathSet = new Set(uniqueMediaPaths);
        const spreadsheetPathSet = new Set(uniqueSpreadsheetPaths);

        let matchedMediaFiles = 0;
        for (const mediaPath of uniqueMediaPaths) {
            if (spreadsheetPathSet.has(mediaPath)) {
                matchedMediaFiles += 1;
            }
        }

        let extraSpreadsheetPaths = 0;
        let suffixOnlyHints = 0;
        for (const spreadsheetPath of uniqueSpreadsheetPaths) {
            if (mediaPathSet.has(spreadsheetPath)) {
                continue;
            }
            const suffixMatch = uniqueMediaPaths.some(
                (mediaPath) => mediaPath.endsWith(`/${spreadsheetPath}`) || spreadsheetPath.endsWith(`/${mediaPath}`),
            );
            if (suffixMatch) {
                suffixOnlyHints += 1;
            } else {
                extraSpreadsheetPaths += 1;
            }
        }

        const missingMediaFiles = uniqueMediaPaths.length - matchedMediaFiles;
        const suffixExample = suffixOnlyHints > 0
            ? findSharedSuffixExample(uniqueMediaPaths, uniqueSpreadsheetPaths)
            : null;

        const lines = [];
        if (matchedMediaFiles === uniqueMediaPaths.length && uniqueMediaPaths.length > 0) {
            lines.push({
                text: `Matched: ${matchedMediaFiles}/${uniqueMediaPaths.length} media files`,
                className: "upload-pathcheck-success fw-semibold",
                icon: "bi bi-check-circle-fill",
            });
        } else if (matchedMediaFiles === 0) {
            lines.push({
                text: `Matched: ${matchedMediaFiles}/${uniqueMediaPaths.length} media files`,
                className: "upload-pathcheck-danger fw-semibold",
            });
        } else {
            lines.push({
                text: `Matched: ${matchedMediaFiles}/${uniqueMediaPaths.length} media files`,
                className: "upload-pathcheck-warning fw-semibold",
            });
        }
        if (missingMediaFiles > 0) {
            lines.push({
                text: `Missing in spreadsheet: ${missingMediaFiles}`,
                className: "upload-pathcheck-warning",
            });
        }
        if (extraSpreadsheetPaths > 0) {
            lines.push({
                text: `Extra in spreadsheet: ${extraSpreadsheetPaths}`,
                className: "upload-pathcheck-warning",
            });
        }
        if (suffixOnlyHints > 0) {
            lines.push({
                text: "Some unmatched paths look similar except for leading directories.",
                className: "upload-pathcheck-warning",
            });
        }
        renderSpreadsheetPathCheck({lines: lines});
        updatePathAdjustmentHint(suffixExample);
        const allMatched = matchedMediaFiles === uniqueMediaPaths.length && uniqueMediaPaths.length > 0;
        setColumnMapperExpanded(!allMatched);
        if (allMatched) {
            setPathAdjustmentExpanded(false);
        }
    }

    async function readSpreadsheetColumnsFromZipFile(zipFile) {
        if (!window.JSZip) {
            return {filename: "", columns: [], rows: []};
        }
        const zip = await window.JSZip.loadAsync(zipFile);
        const spreadsheetEntries = Object.values(zip.files)
            .filter((entry) => !entry.dir && [".csv", ".xlsx"].includes(fileSuffix(entry.name)));

        if (!spreadsheetEntries.length) {
            return {filename: "", columns: [], rows: []};
        }

        spreadsheetEntries.sort((left, right) => {
            const leftName = left.name.split("/").pop();
            const rightName = right.name.split("/").pop();
            if (leftName === normalizedSpreadsheetFilename && rightName !== normalizedSpreadsheetFilename) {
                return -1;
            }
            if (rightName === normalizedSpreadsheetFilename && leftName !== normalizedSpreadsheetFilename) {
                return 1;
            }
            if (fileSuffix(left.name) === ".csv" && fileSuffix(right.name) === ".xlsx") {
                return -1;
            }
            if (fileSuffix(left.name) === ".xlsx" && fileSuffix(right.name) === ".csv") {
                return 1;
            }
            return left.name.localeCompare(right.name);
        });

        const entry = spreadsheetEntries[0];
        if (fileSuffix(entry.name) === ".csv") {
            const text = await entry.async("text");
            const columns = parseCsvHeader(text);
            return {
                filename: entry.name,
                columns: columns,
                rows: columns.length ? text.split(/\r?\n/).slice(1).filter(Boolean).map((line) => {
                    const values = line.split(",").map((value) => value.trim().replace(/^"|"$/g, ""));
                    return Object.fromEntries(columns.map((column, index) => [column, values[index] || ""]));
                }) : [],
            };
        }

        const arrayBuffer = await entry.async("arraybuffer");
        const columns = parseXlsxHeader(arrayBuffer);
        const workbook = window.XLSX.read(arrayBuffer, {type: "array"});
        const firstSheetName = workbook.SheetNames[0];
        const worksheet = firstSheetName ? workbook.Sheets[firstSheetName] : null;
        return {
            filename: entry.name,
            columns: columns,
            rows: worksheet ? window.XLSX.utils.sheet_to_json(worksheet, {defval: ""}) : [],
        };
    }

    async function updateSpreadsheetPreview(spreadsheetFiles, zipFiles) {
        const zipSpreadsheetNames = zipFiles.flatMap(file => (zipContents.get(file) || [])
            .filter(filename => [".csv", ".xlsx"].includes(fileSuffix(filename))));
        if (!spreadsheetFiles.length && !zipSpreadsheetNames.length) {
            spreadsheetButton.classList.add("d-none");
            setSummaryText(spreadsheetSummary, "");
            spreadsheetColumns.textContent = "Upload a CSV or XLSX, or include one in ZIP, to preview columns and map them to expected fields.";
            currentSpreadsheetPreview = null;
            renderColumnMapper([]);
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(false);
            return;
        }

        spreadsheetButton.classList.remove("d-none");
        spreadsheetButton.setAttribute("aria-expanded", "true");
        showPanel("upload-spreadsheet-panel");
        const spreadsheetNames = [
            ...spreadsheetFiles.map((file) => file.name),
            ...zipSpreadsheetNames.map((name) => `${name} inside ZIP`),
        ];
        setSummaryText(spreadsheetSummary, `Spreadsheet detected: ${spreadsheetNames.join(", ")}`);
        const directSpreadsheet = spreadsheetFiles[0] || null;
        const zipSpreadsheet = directSpreadsheet ? null : (zipFiles[0] || null);
        try {
            if (directSpreadsheet) {
                currentSpreadsheetPreview = await readSpreadsheetColumnsFromFile(directSpreadsheet);
                spreadsheetColumns.textContent = describeSpreadsheetColumns(
                    currentSpreadsheetPreview.columns,
                    directSpreadsheet.name,
                );
                renderColumnMapper(currentSpreadsheetPreview.columns);
                return;
            }
            if (zipSpreadsheet) {
                const zipSpreadsheetPreview = await readSpreadsheetColumnsFromZipFile(zipSpreadsheet);
                if (zipSpreadsheetPreview.filename) {
                    currentSpreadsheetPreview = zipSpreadsheetPreview;
                    spreadsheetColumns.textContent =
                        `${describeSpreadsheetColumns(currentSpreadsheetPreview.columns, `${zipSpreadsheetPreview.filename} inside ZIP`)} ` +
                        "Expected fields such as media path, identity, taxon, locality, and datetime can be mapped below.";
                    renderColumnMapper(currentSpreadsheetPreview.columns);
                    return;
                }
            }
        } catch (error) {
            console.warn("Spreadsheet preview failed", error);
            spreadsheetColumns.textContent = "Spreadsheet detected, but column preview failed in the browser. Try reselecting the file or using CSV.";
            currentSpreadsheetPreview = null;
            renderColumnMapper([]);
            updatePathAdjustmentHint(null);
            setColumnMapperExpanded(false);
            return;
        }

        currentSpreadsheetPreview = null;
        spreadsheetColumns.textContent = zipSpreadsheetNames.length
            ? "Spreadsheet found in ZIP. Expected fields such as media path, identity, taxon, locality, and datetime can be mapped after upload preparation."
            : "Spreadsheet detected, but preview is unavailable. You can still upload it and continue with mapping.";
        renderColumnMapper([]);
        updatePathAdjustmentHint(null);
    }

    function normalizeLocalityText(value) {
        return value
            .normalize("NFD")
            .replace(/[\u0300-\u036f]/g, "")
            .toLowerCase()
            .trim();
    }

    function fuzzySubsequenceScore(query, candidate) {
        let queryIndex = 0;
        let score = 0;
        let previousMatchIndex = -1;
        for (let candidateIndex = 0; candidateIndex < candidate.length && queryIndex < query.length; candidateIndex += 1) {
            if (candidate[candidateIndex] !== query[queryIndex]) {
                continue;
            }
            score += previousMatchIndex === candidateIndex - 1 ? 2 : 1;
            previousMatchIndex = candidateIndex;
            queryIndex += 1;
        }
        return queryIndex === query.length ? score : 0;
    }

    function scoreLocalitySuggestion(query, locality) {
        const normalizedQuery = normalizeLocalityText(query);
        const normalizedLocality = normalizeLocalityText(locality);
        if (!normalizedQuery) {
            return 1;
        }
        if (normalizedLocality === normalizedQuery) {
            return 1000;
        }
        if (normalizedLocality.startsWith(normalizedQuery)) {
            return 700 - normalizedLocality.length;
        }
        const substringIndex = normalizedLocality.indexOf(normalizedQuery);
        if (substringIndex >= 0) {
            return 500 - substringIndex - normalizedLocality.length;
        }
        const fuzzyScore = fuzzySubsequenceScore(normalizedQuery, normalizedLocality);
        return fuzzyScore ? 200 + fuzzyScore - normalizedLocality.length : 0;
    }

    function hideLocalitySuggestions() {
        localityInput.setAttribute("aria-expanded", "false");
        localityInput.removeAttribute("aria-activedescendant");
        localitySuggestions.replaceChildren();
        localitySuggestions.classList.add("d-none");
    }

    function chooseLocality(option) {
        localityInput.value = option.textContent;
        updateLocalityWarning();
        hideLocalitySuggestions();
    }

    function renderLocalitySuggestions() {
        hideLocalitySuggestions();
        const query = localityInput.value;
        const suggestions = localities
            .map((name) => ({name: name, score: scoreLocalitySuggestion(query, name)}))
            .filter((item) => item.score > 0)
            .sort((a, b) => b.score - a.score || a.name.localeCompare(b.name))
            .slice(0, 8);

        if (!suggestions.length) return;
        localitySuggestions.classList.remove("d-none");
        localityInput.setAttribute("aria-expanded", "true");
        suggestions.forEach((suggestion, index) => {
            const option = document.createElement("div");
            option.id = "locality-option-" + index;
            option.setAttribute("role", "option");
            option.setAttribute("aria-selected", "false");
            option.className = "list-group-item list-group-item-action py-2";
            option.textContent = suggestion.name;
            // Keep focus on the input until the option click is processed.
            option.addEventListener("mousedown", event => event.preventDefault());
            option.addEventListener("click", () => chooseLocality(option));
            localitySuggestions.appendChild(option);
        });
    }

    localityInput.addEventListener("keydown", event => {
        if (event.isComposing || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const active = localitySuggestions.querySelector('[aria-selected="true"]');
        if (event.key === "Escape" && localitySuggestions.childElementCount) {
            event.preventDefault();
            hideLocalitySuggestions();
        } else if (event.key === "Enter" && active) {
            event.preventDefault();
            chooseLocality(active);
        } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            if (!localitySuggestions.childElementCount) renderLocalitySuggestions();
            const options = Array.from(localitySuggestions.children);
            if (!options.length) return;
            event.preventDefault();
            const down = event.key === "ArrowDown";
            const index = active ? options.indexOf(active) + (down ? 1 : -1) : (down ? 0 : options.length - 1);
            const next = options[(index + options.length) % options.length];
            active?.setAttribute("aria-selected", "false");
            next.setAttribute("aria-selected", "true");
            localityInput.setAttribute("aria-activedescendant", next.id);
            next.scrollIntoView({block: "nearest"});
        }
    });

    function updateLocalityWarning() {
        const value = localityInput.value.trim();
        localityWarning.textContent = value && !localities.includes(value) ? "A new locality will be created." : "";
    }

    function updateUploadTargetUi() {
        const selectedTarget = getSelectedUploadTarget();
        document.querySelectorAll("[data-history-target]").forEach((link) => {
            link.hidden = link.dataset.historyTarget !== selectedTarget;
        });
        if (identifiedDatasetOption) {
            const identifyUpload = selectedTarget === "identification";
            identifiedDatasetOption.classList.toggle("d-none", !identifyUpload);
            if (!identifyUpload && containsIdentitiesInput) {
                containsIdentitiesInput.checked = false;
            }
        }
    }

    function pathWithoutFilename(path) {
        const parts = path.split("/").filter(Boolean);
        return parts.length > 1 ? parts.slice(0, -1) : [];
    }

    function createRoleSelect(index, value) {
        const select = document.createElement("select");
        select.className = "form-select form-select-sm new-upload-path-role";
        select.dataset.index = String(index);
        for (const role of pathRoles) {
            const option = document.createElement("option");
            option.value = role[0];
            option.textContent = role[1];
            if (role[0] === value) {
                option.selected = true;
            }
            select.appendChild(option);
        }
        select.addEventListener("change", updateDirectoryMappingFromUi);
        return select;
    }

    function guessRole(part) {
        if (/^\d{4}-?\d{2}-?\d{2}$/.test(part)) {
            return "check_date";
        }
        return "";
    }

    function renderPathMapper(examplePath) {
        const directoryParts = pathWithoutFilename(examplePath);
        if (!directoryParts.length) {
            pathMapper.innerHTML = '<div class="small text-muted">Upload a directory or files with relative paths to see an example here.</div>';
            directoryStructure.value = "";
            directoryMappingInput.value = "";
            return;
        }

        pathMapper.innerHTML = "";
        const wrapper = document.createElement("div");
        wrapper.className = "d-flex flex-wrap gap-2 align-items-end";

        directoryParts.forEach((part, index) => {
            const item = document.createElement("div");
            item.className = "border rounded p-2 bg-body-tertiary";
            const label = document.createElement("div");
            label.className = "small text-muted mb-1";
            label.textContent = `/${part}`;
            item.appendChild(label);
            const select = createRoleSelect(index, guessRole(part));
            select.setAttribute("aria-label", `Map folder ${part}`);
            item.appendChild(select);
            wrapper.appendChild(item);
        });

        const filename = examplePath.split("/").filter(Boolean).at(-1);
        const fileItem = document.createElement("div");
        fileItem.className = "border rounded p-2";
        fileItem.textContent = "/" + filename;
        wrapper.appendChild(fileItem);

        pathMapper.appendChild(wrapper);
        const hint = document.createElement("div");
        hint.className = "form-text mt-2";
        hint.textContent = "Use Advanced regex to extract metadata from filenames.";
        pathMapper.appendChild(hint);
        updateDirectoryMappingFromUi();
        updateRegexChatGptLink(examplePath);
    }

    function updateRegexChatGptLink(examplePath) {
        if (!regexChatGptLink) {
            return;
        }
        const prefixElement = document.getElementById("path-regex-chatgpt-prefix-lines");
        const suffixElement = document.getElementById("path-regex-chatgpt-suffix");
        const promptPrefixLines = prefixElement ? JSON.parse(prefixElement.textContent) : [];
        const promptSuffix = suffixElement ? JSON.parse(suffixElement.textContent) : "";
        const samplePaths = [
            ...new Set(
                (currentMediaPaths.length ? currentMediaPaths : [examplePath || "taxon/identity/Karel__001.jpg"])
                    .filter(Boolean)
                    .map((path) => path.replace(/\\/g, "/"))
            ),
        ].slice(0, 5);
        const sampleLines = samplePaths.map((path) => `- ${path}`).join("\n");
        const prompt = [...promptPrefixLines, sampleLines, "", promptSuffix].join("\n");
        regexChatGptLink.href = `https://chatgpt.com/?q=${encodeURIComponent(prompt)}`;
    }

    function buildPathRegexFromUi() {
        const selects = Array.from(document.querySelectorAll(".new-upload-path-role"));
        const rolePositions = {};
        for (const select of selects) {
            if (select.value) {
                rolePositions[select.value] = Number(select.dataset.index);
            }
        }
        const positions = Object.values(rolePositions);
        if (!positions.length) {
            return "";
        }
        const maxPosition = Math.max(...positions);
        const parts = [];
        for (let position = 0; position <= maxPosition; position += 1) {
            const matchingRole = Object.keys(rolePositions).find((role) => rolePositions[role] === position);
            parts.push(roleRegexByName[matchingRole] || "[^/]+");
        }
        return `^${parts.join("/")}/[^/]+$`;
    }

    function applyIdentifiedDatasetPathPreset() {
        const selects = Array.from(document.querySelectorAll(".new-upload-path-role"));
        if (!selects.length || !containsIdentitiesInput || !containsIdentitiesInput.checked) {
            return;
        }

        selects.forEach((select) => {
            select.value = "";
        });
        selects.at(-1).value = "identity";
        updateDirectoryMappingFromUi();
        pathRegexInput.value = identityLastDirectoryRegex;
        if (advancedRegexInput) {
            advancedRegexInput.value = identityLastDirectoryRegex;
        }
        showPanel("upload-directory-panel");
    }

    function updateDirectoryMappingFromUi() {
        const selects = Array.from(document.querySelectorAll(".new-upload-path-role"));
        const mapping = {};
        const structure = [];
        for (const select of selects) {
            const role = select.value;
            const index = Number(select.dataset.index);
            if (role) {
                mapping[role] = index;
                structure.push(`{${role}}`);
            } else {
                structure.push("*");
            }
        }
        directoryStructure.value = structure.filter((part) => part !== "*").length ? structure.join("/") : "";
        directoryMappingInput.value = JSON.stringify(mapping);
        const generatedRegex = buildPathRegexFromUi();
        pathRegexInput.value = generatedRegex;
        if (advancedRegexInput && !advancedDirectoryPanel.classList.contains("show")) {
            advancedRegexInput.value = generatedRegex;
        }
    }

    async function updateFileSummary() {
        errorBox.hidden = true;
        const files = selectedEntries.map(entry => entry.file);
        summarizeFiles(files);
        readFailed = false;
        const issue = selectionIssue();
        setSummaryText(fileSummary, issue);
        if (issue) relativePathsInput.value = "";
        readingFiles = true;
        updateWizardUi();
        try {
            if (!issue) await readMetadata(files);
        } catch (error) {
            readFailed = true;
            showError("Could not read the file details. Check your selection and try again.");
        } finally {
            readingFiles = false;
            for (const picker of [fileInput, folderInput]) {
                picker.setAttribute("aria-invalid", String(Boolean(issue || readFailed)));
            }
            renderSelectedFiles();
            updateWizardUi();
        }
    }

    async function readMetadata(files) {
        // Manifest indices refer to payload files in multipart order, with the spreadsheet omitted.
        const mediaEntries = selectedEntries.filter(entry => !isSpreadsheet(entry.file));
        const manifest = mediaEntries.map((entry, index) => ({
            index: index,
            filename: entry.filename,
            relative_path: entry.relative_path,
        }));
        relativePathsInput.value = JSON.stringify(manifest);

        const spreadsheetFiles = files.filter(isSpreadsheet);
        const zipFiles = files.filter(isZip);
        const relativePaths = manifest.map((item) => item.relative_path);
        for (const file of zipFiles) {
            if (!zipContents.has(file)) {
                // A failed browser preview does not disqualify an archive from upload.
                zipContents.set(file, await listZipFilenames(file).catch(() => null));
            }
        }
        const zipMediaPaths = zipFiles.flatMap(file => (zipContents.get(file) || []).filter(isMediaPath));
        if (zipFiles.some(file => Array.isArray(zipContents.get(file))) && !zipMediaPaths.length) {
            readFailed = true;
            setSummaryText(fileSummary, "The ZIP archive must contain at least one media file.");
            return;
        }
        currentMediaPaths = [
            ...relativePaths.filter(isMediaPath),
            ...zipMediaPaths,
        ];
        const pathsForMapping = [
            ...relativePaths.filter((path) => path.includes("/")),
            ...zipMediaPaths.filter((path) => path.includes("/")),
        ];
        setSummaryText(pathSummary, pathsForMapping.length
            ? `Folder paths found for ${pathsForMapping.length} ${pathsForMapping.length === 1 ? "file" : "files"}.`
            : "");

        if (pathsForMapping.length) {
            directoryBadge.classList.remove("d-none");
            renderPathMapper(pathsForMapping[0]);
            applyIdentifiedDatasetPathPreset();
        } else {
            directoryBadge.classList.add("d-none");
            renderPathMapper("");
            if (!advancedDirectoryPanel.classList.contains("show")) {
                pathRegexInput.value = advancedRegexInput.value = "";
            }
        }

        await updateSpreadsheetPreview(spreadsheetFiles, zipFiles);

        // Update inferred values without overwriting manual edits when the selection changes.
        const inferred = mediaEntries.length === 1 ? parseZipMetadata(mediaEntries[0].filename) : null;
        if (!localityInput.value || localityInput.value === zipDefaults?.locality) {
            localityInput.value = inferred?.locality || "";
        }
        if (!checkedAtInput.value || checkedAtInput.value === zipDefaults?.date) {
            checkedAtInput.value = inferred?.date || "";
        }
        zipDefaults = inferred;
        updateLocalityWarning();
    }

    clearFiles.addEventListener("click", async () => {
        selectedEntries = [];
        syncSelectedEntriesToInput();
        selectionNote.hidden = true;
        pathAdjustmentConfig = {remove_prefix: "", add_prefix: ""};
        syncSpreadsheetPathAdjustmentInput();
        pathRegexInput.value = advancedRegexInput.value = "";
        await updateFileSummary();
        fileInput.focus();
    });
    document.getElementById("folder-picker").hidden = !("webkitdirectory" in folderInput);
    for (const picker of [fileInput, folderInput]) {
        picker.addEventListener("change", async () => {
            mergeSelectedEntries(Array.from(picker.files, file => createSelectedEntry(file)));
            if (picker === folderInput) folderInput.value = "";
            await updateFileSummary();
        });
    }
    fileInput.addEventListener("cancel", syncSelectedEntriesToInput);
    editFiles.addEventListener("click", () => goToStep(0));
    prevStepButton.addEventListener("click", () => goToStep(currentStep - 1));
    nextStepButton.addEventListener("click", () => {
        if (currentStep === 1 && !checkedAtInput.reportValidity()) return;
        goToStep(currentStep + 1);
    });
    localityInput.parentElement.addEventListener("focusout", event => {
        if (!localityInput.parentElement.contains(event.relatedTarget)) hideLocalitySuggestions();
    });
    localityInput.addEventListener("focus", renderLocalitySuggestions);
    localityInput.addEventListener("input", function () {
        updateLocalityWarning();
        renderLocalitySuggestions();
    });
    uploadTargetInputs.forEach((input) => input.addEventListener("change", updateUploadTargetUi));
    if (containsIdentitiesInput) {
        containsIdentitiesInput.addEventListener("change", function () {
            if (containsIdentitiesInput.checked) {
                applyIdentifiedDatasetPathPreset();
            }
        });
    }
    advancedRegexInput.addEventListener("input", function () {
        pathRegexInput.value = advancedRegexInput.value;
    });
    advancedDirectoryPanel.addEventListener("show.bs.collapse", function () {
        pathBasicPanel.classList.add("d-none");
        if (!advancedRegexInput.value) {
            advancedRegexInput.value = pathRegexInput.value || buildPathRegexFromUi();
        }
    });
    advancedDirectoryPanel.addEventListener("hide.bs.collapse", function () {
        pathBasicPanel.classList.remove("d-none");
        updateDirectoryMappingFromUi();
    });
    if (applyPathAdjustmentButton) {
        applyPathAdjustmentButton.addEventListener("click", function () {
            pathAdjustmentConfig = {...pendingPathAdjustmentConfig};
            syncSpreadsheetPathAdjustmentInput();
            updateColumnMappingFromUi();
        });
    }
    if (clearPathAdjustmentButton) {
        clearPathAdjustmentButton.addEventListener("click", function () {
            pathAdjustmentConfig = {remove_prefix: "", add_prefix: ""};
            syncSpreadsheetPathAdjustmentInput();
            updateColumnMappingFromUi();
        });
    }
    if (spreadsheetPathAdjustmentInput) {
        spreadsheetPathAdjustmentInput.value = JSON.stringify(pathAdjustmentConfig);
    }

    window.addEventListener("dragover", preventBrowserDropNavigation);
    window.addEventListener("drop", preventBrowserDropNavigation);

    dropzone.addEventListener("dragenter", function (event) {
        preventBrowserDropNavigation(event);
        dropzone.classList.add("border-primary");
    });

    dropzone.addEventListener("dragover", function (event) {
        preventBrowserDropNavigation(event);
        dropzone.classList.add("border-primary");
    });

    dropzone.addEventListener("dragleave", function (event) {
        event.stopPropagation();
        dropzone.classList.remove("border-primary");
    });

    dropzone.addEventListener("drop", function (event) {
        preventBrowserDropNavigation(event);
        dropzone.classList.remove("border-primary");
        if (readingFiles) return;
        readingFiles = true;
        updateWizardUi();
        handleDroppedItems(event.dataTransfer).catch(() => {
            readingFiles = false;
            updateWizardUi();
            showError("Could not read this folder. Try choosing files instead.");
        });
    });

    function readEntryFile(entry) {
        return new Promise((resolve, reject) => {
            entry.file(resolve, reject);
        });
    }

    function readDirectoryEntries(reader) {
        return new Promise((resolve, reject) => {
            reader.readEntries(resolve, reject);
        });
    }

    async function collectEntryFiles(entry, prefix, collected) {
        if (entry.isFile) {
            const file = await readEntryFile(entry);
            collected.push(createSelectedEntry(file, `${prefix}${file.name}`));
            return;
        }

        if (!entry.isDirectory) return;

        const reader = entry.createReader();
        let entries = await readDirectoryEntries(reader);
        while (entries.length) {
            for (const child of entries) {
                await collectEntryFiles(child, `${prefix}${entry.name}/`, collected);
            }
            entries = await readDirectoryEntries(reader);
        }
    }

    async function handleDroppedItems(dataTransfer) {
        const items = Array.from(dataTransfer.items || []);
        const entries = items
            .map((item) => item.webkitGetAsEntry ? item.webkitGetAsEntry() : null)
            .filter(Boolean);
        const hasDirectory = entries.some((entry) => entry.isDirectory);

        if (!hasDirectory) {
            mergeSelectedEntries(
                Array.from(dataTransfer.files || []).map((file) => createSelectedEntry(file))
            );
            await updateFileSummary();
            return;
        }

        const collected = [];
        for (const entry of entries) {
            await collectEntryFiles(entry, "", collected);
        }

        mergeSelectedEntries(collected);
        await updateFileSummary();
        if (!collected.length) showError("No files were found in this folder.");
    }

    function setProgress(percent) {
        progressBar.style.width = `${percent}%`;
        progressBar.textContent = `${percent}%`;
        progressBar.setAttribute("aria-valuenow", percent);
    }

    function uploadFailed(message) {
        isUploading = false;
        phase.textContent = "";
        progress.classList.add("d-none");
        updateWizardUi();
        showError(message);
    }

    form.addEventListener("submit", function (event) {
        event.preventDefault();
        if (submitButton.disabled || currentStep !== 2) return;
        syncSelectedEntriesToInput();
        const formData = new FormData(form);
        errorBox.hidden = true;
        progress.classList.remove("d-none");
        setProgress(0);
        isUploading = true;
        updateWizardUi();

        const xhr = new XMLHttpRequest();
        xhr.open("POST", window.location.href);
        xhr.responseType = "json";
        // A slow transfer is not a failure. Never cancel or repeat a POST on a timer.
        let delay;
        function watchProgress(message) {
            clearTimeout(delay);
            delay = setTimeout(() => { phase.textContent = message; }, 30000);
        }
        function transferring() {
            const message = "Uploading files. Keep this page open.";
            if (phase.textContent !== message) phase.textContent = message;
            watchProgress("No transfer progress for 30 seconds. Check your connection and keep this page open.");
        }
        transferring();
        xhr.upload.addEventListener("progress", event => {
            transferring();
            if (event.lengthComputable) setProgress(Math.round((event.loaded / event.total) * 100));
        });
        xhr.upload.addEventListener("load", () => {
            progress.classList.add("d-none");
            watchProgress("Still waiting for upload confirmation. Keep this page open to avoid submitting twice.");
            phase.textContent = "Files transferred. Checking the upload…";
            submitButton.querySelector("span").textContent = "Checking…";
        });
        xhr.addEventListener("load", () => {
            clearTimeout(delay);
            if (xhr.status === 413) {
                uploadFailed("This upload exceeds the server limit. Try a smaller batch of media files.");
                return;
            }
            if ([401, 403].includes(xhr.status)) {
                uploadFailed("Upload not authorized. Check your sign-in and workgroup access before trying again.");
                return;
            }
            if (xhr.status >= 500) {
                uploadFailed("The server could not confirm the upload. Check Uploads before trying again.");
                return;
            }
            const response = xhr.response;
            if (!response?.ok || !response.html) {
                const errors = Object.values(response?.errors || {}).flat().map(error => error.message);
                if (!errors.length && response?.html) {
                    const page = new DOMParser().parseFromString(response.html, "text/html");
                    errors.push(page.querySelector("p")?.textContent.trim());
                }
                uploadFailed(errors.join("\n") || "Upload failed. Check your files and connection, then try again.");
                return;
            }
            isUploading = false;
            setProgress(100);
            const result = document.createElement("section");
            result.className = "upload-result";
            result.tabIndex = -1;
            result.innerHTML = '<i class="bi bi-check-circle" aria-hidden="true"></i>' + response.html;
            result.querySelector("a")?.setAttribute("class", "upload-link");
            form.replaceWith(result);
            result.focus();
        });
        function interrupted() {
            clearTimeout(delay);
            uploadFailed("Upload interrupted. Check Uploads before trying again.");
        }
        xhr.addEventListener("error", interrupted);
        xhr.addEventListener("abort", interrupted);
        xhr.addEventListener("timeout", interrupted);
        xhr.send(formData);
    });

    window.addEventListener("beforeunload", function (event) {
        if (!isUploading) {
            return;
        }
        event.preventDefault();
        event.returnValue = "An upload is in progress. Are you sure you want to leave?";
    });

    updateFileSummary();
    updateUploadTargetUi();
    updateRegexChatGptLink("");
})();
