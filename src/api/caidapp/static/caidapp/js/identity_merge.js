const mergeForm = document.getElementById("merge-suggestions-form");
if (mergeForm) {
    const checkboxes = Array.from(mergeForm.querySelectorAll('input[name="suggestions"]'));
    const selectedCount = document.getElementById("merge-selected-count");
    const mergeSelected = document.getElementById("merge-selected-submit");
    const updateSelection = () => {
        const selected = checkboxes.filter(checkbox => checkbox.checked).length;
        if (selectedCount) selectedCount.textContent = `${selected} selected`;
        if (mergeSelected) mergeSelected.disabled = selected === 0;
    };
    document.getElementById("select-all-merge-suggestions")?.addEventListener("click", () => {
        checkboxes.forEach(checkbox => { checkbox.checked = true; });
        updateSelection();
    });
    document.getElementById("select-distance-zero-merge-suggestions")?.addEventListener("click", () => {
        checkboxes.forEach(checkbox => { checkbox.checked = Number(checkbox.dataset.distance) === 0; });
        updateSelection();
    });
    document.getElementById("clear-merge-suggestions")?.addEventListener("click", () => {
        checkboxes.forEach(checkbox => { checkbox.checked = false; });
        updateSelection();
    });
    mergeForm.addEventListener("change", updateSelection);
    mergeForm.addEventListener("submit", event => {
        const confirmation = event.submitter?.dataset.confirm;
        if (confirmation && !window.confirm(confirmation)) event.preventDefault();
        if (event.submitter === mergeSelected) {
            const count = checkboxes.filter(checkbox => checkbox.checked).length;
            if (!count || !window.confirm(`Merge ${count} selected pairs in the displayed direction? Source identities will be removed.`)) {
                event.preventDefault();
            }
        }
    });
    updateSelection();
}

document.querySelectorAll("form[data-merge-confirm]").forEach(form => {
    form.addEventListener("submit", event => {
        if (!window.confirm(form.dataset.mergeConfirm)) event.preventDefault();
    });
});
document.querySelectorAll("form[data-merge-start]").forEach(form => {
    form.addEventListener("submit", () => {
        form.querySelector("button[type=submit]").disabled = true;
    });
});

const swap = document.getElementById("swap-merge-direction");
if (swap) {
    const form = document.getElementById("merge-identities-form");
    const initialValues = form ? new URLSearchParams(new FormData(form)).toString() : "";
    const updateSwapUrl = () => {
        const from = document.querySelector("#merge-from-carousel .carousel-item.active");
        const to = document.querySelector("#merge-to-carousel .carousel-item.active");
        const url = new URL(swap.href, window.location.href);
        url.searchParams.set("from_mediafile_id", to?.dataset.mediafileId || "");
        url.searchParams.set("to_mediafile_id", from?.dataset.mediafileId || "");
        swap.href = url.pathname + url.search;
    };
    document.querySelectorAll("[data-merge-side]").forEach(carousel => {
        carousel.addEventListener("slid.bs.carousel", updateSwapUrl);
    });
    swap.addEventListener("click", event => {
        if (form && new URLSearchParams(new FormData(form)).toString() !== initialValues &&
            !window.confirm("Swap direction and reset your changes to the merged identity details?")) {
            event.preventDefault();
        }
    });
}

const progress = document.querySelector(".merge-progress[data-status-url]");
if (progress) {
    const meter = document.getElementById("merge-suggestions-progress-bar");
    const meta = document.getElementById("merge-suggestions-progress-meta");
    const message = document.getElementById("merge-suggestions-status-message");
    const renderProgress = state => {
        const total = Number(state.total || 0);
        const current = Number(state.current || 0);
        if (total > 0) {
            meter.value = Math.max(0, Math.min(100, Math.round(current / total * 100)));
            meta.textContent = `Compared ${current} of ${total} identity pairs · ${Number(state.suggestions_count || 0)} suggestions`;
        } else {
            meter.removeAttribute("value");
            meta.textContent = "Preparing worker state…";
        }
        if (state.message) message.textContent = state.message;
    };
    const pollStatus = async () => {
        try {
            const response = await fetch(progress.dataset.statusUrl, {
                signal: AbortSignal.timeout?.(20000), cache: "no-store",
                headers: {"X-Requested-With": "XMLHttpRequest"}, credentials: "same-origin"
            });
            if (!response.ok) throw new Error("Status unavailable");
            const data = await response.json();
            renderProgress(data.progress || {});
            if (data.status === "success" && data.redirect_url) {
                window.location.href = data.redirect_url;
            } else if (["error", "cancelled", "idle"].includes(data.status)) {
                window.location.reload();
            } else {
                window.setTimeout(pollStatus, 1500);
            }
        } catch {
            meta.textContent = "Could not refresh progress. Retrying…";
            window.setTimeout(pollStatus, 2500);
        }
    };
    renderProgress(JSON.parse(document.getElementById("merge-suggestions-initial-progress").textContent));
    pollStatus();
}
