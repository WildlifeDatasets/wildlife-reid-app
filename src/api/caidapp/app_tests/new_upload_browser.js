(async function () {
    const result = document.createElement("output");
    result.id = "browser-test-result";
    document.body.appendChild(result);

    function assert(condition, message) {
        if (!condition) throw new Error(message);
    }

    const byId = (id) => document.getElementById(id);
    const form = byId("new-upload-form");
    const next = byId("new-upload-next");
    const picker = byId("id_upload_files");
    const folderPicker = byId("upload-folder");
    const messages = byId("new-upload-file-summary");
    const error = byId("upload-error");
    const zipFixture = (id) => Uint8Array.from(atob(JSON.parse(byId(id).textContent)), char => char.charCodeAt(0));
    const zipBytes = zipFixture("zip-fixture");
    const zip = new File([zipBytes], "Brdy_2026-05-01.ZIP");
    const otherZip = new File([zipBytes], "other.zip");
    const emptyZip = new File([zipFixture("empty-zip-fixture")], "empty.zip");
    const csv = new File(["original_path\ndataset/north/first.jpg\n"], "metadata.csv");
    const xlsx = new File(["spreadsheet fixture"], "metadata.xlsx");
    const first = new File(["first bytes"], "first.jpg");
    const second = new File(["second bytes"], "second.mp4");
    const legacy = new File(["spreadsheet fixture"], "old.xls");
    const notes = new File(["notes"], "notes.txt");
    Object.defineProperty(first, "webkitRelativePath", {value: "dataset/north/first.jpg"});
    Object.defineProperty(second, "webkitRelativePath", {value: "dataset/south/second.mp4"});

    async function waitForSelection() {
        for (let attempt = 0; picker.disabled && attempt < 300; attempt += 1) {
            await new Promise(resolve => setTimeout(resolve, 10));
        }
        assert(!picker.disabled, "The file selection did not finish loading");
    }

    async function select(files, input = picker) {
        const transfer = new DataTransfer();
        files.forEach(file => transfer.items.add(file));
        input.files = transfer.files;
        input.dispatchEvent(new Event("change", {bubbles: true}));
        await waitForSelection();
    }

    async function clear() {
        byId("clear-files").click();
        await waitForSelection();
    }

    const submissions = [];
    let status = 400;
    window.XMLHttpRequest = class extends EventTarget {
        constructor() {
            super();
            this.upload = new EventTarget();
        }
        open() {}
        send(data) {
            submissions.push(data);
            this.status = status;
            this.upload.dispatchEvent(new Event("load"));
            assert(byId("upload-phase").textContent.includes("Checking"), "Missing server validation phase");
            assert(byId("new-upload-progress").classList.contains("d-none"), "Transfer meter still visible");
            if (!status) {
                this.dispatchEvent(new Event("error"));
                return;
            }
            this.response = {ok: false, errors: {upload_files: [{message: "Correct the selection and retry."}]}};
            this.dispatchEvent(new Event("load"));
        }
    };

    try {
        await waitForSelection();
        const guide = byId("upload-guide");
        assert(guide.open === matchMedia("(min-width: 900px)").matches, "Incorrect initial upload guide state");
        guide.querySelector("summary").click();
        assert(guide.open !== matchMedia("(min-width: 900px)").matches, "Upload guide did not toggle");
        assert(next.disabled, "An empty selection should block Continue");
        for (const [files, message] of [
            [[zip, otherZip], "Choose only one ZIP archive"],
            [[zip, first], "Upload a ZIP archive or individual media files"],
            [[first, csv, xlsx], "Keep one CSV or XLSX spreadsheet"],
            [[zip, csv, xlsx], "Keep one CSV or XLSX spreadsheet"],
            [[csv], "Upload must contain a ZIP archive or at least one media file"],
            [[legacy, first], "XLS spreadsheets"],
            [[notes], "Unsupported file type"],
            [[emptyZip], "The ZIP archive must contain at least one media file"],
        ]) {
            await select(files);
            assert(next.disabled, `Continue was enabled for ${files.map(file => file.name)}`);
            assert(picker.getAttribute("aria-invalid") === "true", "The invalid selection was not announced");
            assert(picker.getAttribute("aria-describedby") === messages.id, "The file error is not linked");
            assert(messages.textContent.includes(message), `Missing validation message: ${message}`);
            form.dispatchEvent(new Event("submit", {cancelable: true}));
            assert(submissions.length === 0, "Invalid selection was submitted");
            await clear();
        }

        await select([first, notes]);
        assert(!next.disabled, "Media may be uploaded together with auxiliary files");
        await clear();

        await select([zip]);
        assert(!next.disabled, "A ZIP archive alone should be accepted");
        assert(byId("id_locality_at_upload").value === "Brdy", "ZIP filename locality was not inferred");
        assert(byId("id_locality_check_at").value === "2026-05-01", "ZIP filename date was not inferred");
        await select([first]);
        assert(next.disabled, "Adding a media file to a ZIP should block Continue");
        document.querySelector('[aria-label="Remove first.jpg"]').click();
        await waitForSelection();
        assert(!next.disabled, "Removing the invalid file should recover the selection");
        assert(picker.getAttribute("aria-invalid") === "false", "Stale file validation error");
        await select([csv]);
        assert(!next.disabled, "A ZIP archive and one external spreadsheet should be accepted");
        await clear();

        await select([xlsx, zip]);
        assert(!next.disabled, "A ZIP archive and one external XLSX should be accepted");
        await clear();

        await select([first, second], folderPicker);
        assert(!next.disabled, "Individual media files should be accepted through the folder picker");
        next.click();
        assert(byId("edit-files").hidden, "Back and Edit files duplicate each other during setup");
        byId("id_read_timestamp_ocr").checked = true;
        next.click();
        assert(byId("review-ocr").textContent === "Yes", "Review omitted timestamp processing");
        byId("id_ml_consent").checked = true;
        const drag = new DataTransfer();
        drag.items.add(zip);
        byId("new-upload-dropzone").dispatchEvent(new DragEvent("drop", {dataTransfer: drag, bubbles: true}));
        await waitForSelection();
        assert(byId("new-upload-submit").disabled, "An invalid drop during review should disable upload");
        form.requestSubmit();
        assert(submissions.length === 0, "Invalid selection was submitted from review");
        byId("edit-files").click();
        await clear();

        const expected = [
            {index: 0, filename: "first.jpg", relative_path: "dataset/north/first.jpg"},
            {index: 1, filename: "second.mp4", relative_path: "dataset/south/second.mp4"},
        ];
        for (let position = 0; position < 3; position += 1) {
            const files = [first, second];
            files.splice(position, 0, csv);
            await select(files, folderPicker);
            assert(!next.disabled, `Spreadsheet position ${position} blocked Continue`);
            next.click();
            next.click();
            byId("id_ml_consent").checked = true;
            form.requestSubmit();
            const data = submissions.at(-1);
            assert(submissions.length === position + 1, "The valid selection did not submit");
            assert(data.get("upload_relative_paths") === JSON.stringify(expected), `Wrong manifest at ${position}`);
            assert(
                data.getAll("upload_files").map(file => file.name).join() === files.map(file => file.name).join(),
                `Multipart file order changed at ${position}`,
            );
            assert(!error.hidden && error.textContent.includes("retry"), "Server validation error was not shown");
            assert(!byId("new-upload-submit").disabled, "Upload error left the wizard unable to retry");
            if (position === 2) {
                for (const [code, message] of [[413, "smaller batch"], [403, "sign-in"], [503, "Check Uploads"], [0, "interrupted"]]) {
                    status = code;
                    form.requestSubmit();
                    assert(error.textContent.includes(message), "Missing guidance for " + code);
                    assert(!byId("new-upload-submit").disabled, "Retry unavailable after " + code);
                    assert(!byId("upload-phase").textContent, "Stale progress after " + code);
                }
            }
            byId("edit-files").click();
            await clear();
        }
        result.dataset.result = "passed";
    } catch (failure) {
        result.dataset.result = "failed";
        result.textContent = failure.stack;
    } finally {
        await fetch("/test-finished", {method: "POST"});
    }
})();
