document.addEventListener("DOMContentLoaded", function () {
    const $ = window.jQuery;
    if (!$ || !$.fn.select2) return;

    $("select.js-identity-parent").select2({
        width: "100%",
        placeholder: "Search by name or code",
        allowClear: true,
    });
});
