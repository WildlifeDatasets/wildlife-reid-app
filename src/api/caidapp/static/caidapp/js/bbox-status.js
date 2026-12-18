const refreshToggle = document.getElementById("bbox-refresh-toggle");
let refreshTimeout;

function scheduleRefresh() {
    refreshTimeout = window.setTimeout(() => window.location.reload(), 3000);
}
refreshToggle.addEventListener("click", () => {
    const paused = refreshToggle.getAttribute("aria-pressed") !== "true";
    refreshToggle.setAttribute("aria-pressed", String(paused));
    if (paused) {
        window.clearTimeout(refreshTimeout);
        refreshToggle.textContent = "Resume auto-refresh";
    } else {
        refreshToggle.textContent = "Pause auto-refresh";
        scheduleRefresh();
    }
});
scheduleRefresh();
