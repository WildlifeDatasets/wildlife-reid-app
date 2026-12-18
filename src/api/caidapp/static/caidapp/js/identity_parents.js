document.addEventListener("DOMContentLoaded", function () {
    const $ = window.jQuery;
    if (!$ || !$.fn.select2) return;

    $("select.js-identity-parent").each(function () {
        const field = $(this);
        const workspaceField = field.closest(".identity-form-field");
        const options = {width: "100%", placeholder: "Search by name or code", allowClear: true};
        if (workspaceField.length) options.dropdownParent = workspaceField;
        field.select2(options);

        const label = this.labels && this.labels[0];
        if (!label) return;
        label.id = label.id || this.id + "-label";
        const selection = field.next(".select2-container").find(".select2-selection");
        const rendered = selection.find(".select2-selection__rendered");
        rendered.removeAttr("role aria-readonly");
        selection.attr("aria-labelledby", label.id + " " + rendered.attr("id"));
        field.on("select2:open", () => {
            const search = field.data("select2").dropdown.$search;
            if (search) search.attr("aria-label", "Search " + label.textContent.trim());
        });
    });
});
