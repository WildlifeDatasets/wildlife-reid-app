const comparisonStatusUrl = document.getElementById("comparison-status-url");
const comparisonStatus = document.getElementById("comparison-status");
const comparisonMessage = document.getElementById("comparison-progress");

async function refreshComparison() {
    try {
        const response = await fetch(JSON.parse(comparisonStatusUrl.textContent), {signal: AbortSignal.timeout?.(20000), headers: {"Accept": "application/json"}, cache: "no-store"});
        if (!response.ok || response.redirected) throw new Error("Refresh failed");
        const status = await response.json();
        if (status.is_terminal) {
            window.location.reload();
            return;
        }
        comparisonStatus.textContent = status.status_label;
        comparisonStatus.dataset.status = status.status;
        comparisonMessage.textContent = status.message || "";
    } catch {
        comparisonMessage.textContent = "Could not refresh the comparison. Retrying shortly.";
    }
    window.setTimeout(refreshComparison, 4000);
}
if (comparisonStatusUrl) window.setTimeout(refreshComparison, 4000);

for (const image of document.querySelectorAll(".comparison-record-preview img")) {
    const showFallback = () => {
        image.parentElement.hidden = true;
        image.parentElement.nextElementSibling.hidden = false;
    };
    image.addEventListener("error", showFallback);
    if (image.complete && !image.naturalWidth) showFallback();
}
