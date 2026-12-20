function pollTaskStatus(taskId, alertTimeout, handlers = {}) {
    const onError = handlers.onError || (message => alert(message));
    $.get(`/caidapp/check_zip_status/${encodeURIComponent(taskId)}/`, data => {
        if (data.status === "ready" && data.download_url) {
            clearTimeout(alertTimeout);
            if (handlers.onReady) {
                handlers.onReady(data.download_url);
            } else {
                const link = document.createElement("a");
                link.href = data.download_url;
                document.body.appendChild(link);
                link.click();
                link.remove();
            }
        } else if (data.status === "pending") {
            setTimeout(() => pollTaskStatus(taskId, alertTimeout, handlers), 3000);
        } else {
            clearTimeout(alertTimeout);
            onError(data.message || "ZIP preparation failed.");
        }
    }).fail(() => {
        clearTimeout(alertTimeout);
        onError("Could not retrieve export status. Check the export task for updates.");
    });
}

function buildDownloadZipUrl(button) {
    const uploadedarchiveId = button.data("id");
    let baseUrl = button.data("base-url") || button.attr("href");
    if (!baseUrl || baseUrl === "#") {
        baseUrl = uploadedarchiveId
            ? `/caidapp/download_zip_for_mediafiles/${uploadedarchiveId}/`
            : "/caidapp/download_zip_for_mediafiles/";
    }
    const queryString = button.data("query-string") || "";
    const container = button.closest(".download-config, .dropdown-item-text");
    if (button.data("beta-stability")) {
        const params = new URLSearchParams(queryString);
        const profiles = container.find(".beta-export-profile:checked");
        if (!profiles.length) throw new Error("Select at least one embedding profile.");
        profiles.each(function() { params.append("profile", this.value); });
        if (container.find("#beta-export-images").prop("checked")) params.set("include_images", "1");
        if (container.find("#beta-export-partial").prop("checked")) params.set("allow_partial", "1");
        return `${baseUrl}?${params.toString()}`;
    }
    const exportScheme = container.find("#downloadExportScheme").val() || "species_identity";
    const exportTemplate = container.find("#downloadExportTemplate").val() || "";

    if (exportScheme === "custom" && !exportTemplate.trim()) {
        throw new Error("Custom export template is empty.");
    }

    const params = new URLSearchParams(queryString);
    params.set("export_scheme", exportScheme);
    if (exportScheme === "custom" && exportTemplate.trim()) {
        params.set("export_path_template", exportTemplate.trim());
    } else {
        params.delete("export_path_template");
    }
    container.find(".download-export-column:checked").each(function() {
        params.append("columns", this.value);
    });

    const serialized = params.toString();
    return serialized ? `${baseUrl}?${serialized}` : baseUrl;
}


function startInlineZipExport(button, url, status) {
    const link = $("<a>").text("View export task");
    const message = $("<p>");
    status.empty().append(message, link).addClass("workspace-notice").prop("hidden", false);
    link.prop("hidden", true);
    button.prop("disabled", true);

    function showMessage(text, failed = false) {
        message.text(text);
        status.toggleClass("is-danger", failed);
    }

    function fail(text) {
        showMessage(text, true);
        button.prop("disabled", false);
    }

    showMessage("Requesting ZIP export…");
    $.get(url, data => {
        if (data.detail_url) link.attr("href", data.detail_url).prop("hidden", false);
        if (!data.task_id) {
            fail("The export did not return a task ID.");
            return;
        }
        showMessage("Preparing ZIP. You can leave this page and retrieve the download from Task history.");
        pollTaskStatus(data.task_id, null, {
            onReady(downloadUrl) {
                showMessage("ZIP ready. Your download will start automatically.");
                const download = $("<a>").attr("href", downloadUrl).text("Download ZIP");
                status.append($("<div>").append(download));
                download[0].click();
                button.prop("disabled", false);
            },
            onError: fail,
        });
    }).fail(xhr => fail(xhr.responseJSON?.message || "Could not start the ZIP export."));
}

$(document).on("click", ".download-mediafiles-button", function(event) {
    event.preventDefault(); // Prevent default link behavior

    console.log("Starting download of media files in javascript");
    const button = $(this);
    const inlineStatus = button.closest(".download-config").find("[data-export-status]");
    let uploadedarchiveUrl;
    try {
        uploadedarchiveUrl = buildDownloadZipUrl(button);
    } catch (error) {
        if (inlineStatus.length) {
            inlineStatus.text(error.message).addClass("workspace-notice is-danger").prop("hidden", false);
        } else {
            alert(error.message);
        }
        return;
    }
    if (inlineStatus.length) {
        startInlineZipExport(button, uploadedarchiveUrl, inlineStatus);
        return;
    }
    console.log("url=");
    console.log(uploadedarchiveUrl);

    // Set a timeout to show an additional alert if the download isn't ready after 5 seconds
    const alertTimeout = setTimeout(function() {
        alert("The file is being prepared. The download will start automatically once it's ready.");
    }, 500);
    console.log("Preparing ZIP with media files");
    // Send the request for this specific group
    $.get(uploadedarchiveUrl, function(data) {
        console.log("Calling pollTaskStatus(data), data=");
        console.log(data);
        if (data.detail_url) {
            const notice = $("<div>").addClass("alert alert-info mt-2").text("Export requested. You can leave this page and download it later from Tasks. ");
            $("<a>").attr("href", data.detail_url).text("View export task").appendTo(notice);
            button.after(notice);
        }
        pollTaskStatus(data.task_id, alertTimeout); // Reuse pollTaskStatus logic
    }).fail(function(xhr) {
        clearTimeout(alertTimeout);
        console.error("An error occurred while starting the download process.");
        const message = xhr.responseJSON && xhr.responseJSON.message
            ? xhr.responseJSON.message
            : "An error occurred while starting the download process.";
        alert(message);
    });
});


