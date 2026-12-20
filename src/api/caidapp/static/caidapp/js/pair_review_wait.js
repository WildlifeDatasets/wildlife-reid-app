(() => {
    const status = document.querySelector("[data-review-status]");
    let delay = 400;
    async function check() {
        try {
            const response = await fetch(status.dataset.reviewStatus, {cache: "no-store"});
            if (response.redirected || !response.ok) {
                window.location.reload();
                return;
            }
            const result = await response.json();
            if (!result.busy || (result.retryable && status.dataset.retryable !== "yes")) {
                window.location.reload();
                return;
            }
        } catch {
            status.textContent = "Connection interrupted. Checking again…";
        }
        delay = Math.min(5000, delay * 1.5);
        setTimeout(check, delay);
    }
    setTimeout(check, delay);
})();
