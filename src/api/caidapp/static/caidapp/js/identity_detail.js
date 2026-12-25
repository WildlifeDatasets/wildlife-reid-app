const copyLink = document.getElementById("identity-copy-link");
if (copyLink) {
    copyLink.addEventListener("click", async () => {
        const status = document.getElementById("identity-copy-status");
        try {
            await navigator.clipboard.writeText(window.location.href);
            status.textContent = "Link copied.";
        } catch {
            status.textContent = "Copy the link from the browser address bar.";
        }
    });
}
