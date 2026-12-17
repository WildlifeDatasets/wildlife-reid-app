(function () {
    function initializeGalleries(root) {
        for (const gallery of root.querySelectorAll(".confirmation-gallery")) {
            const images = Array.from(gallery.querySelectorAll("img"));
            const controls = gallery.querySelector(".confirmation-gallery-controls");
            if (images.length < 2) continue;
            const count = controls.querySelector(".confirmation-reference-count");
            let index = 0;
            function showReference() {
                images.forEach((image, position) => { image.hidden = position !== index; });
                count.textContent = `${index + 1} of ${images.length}`;
            }
            showReference();
            gallery.dataset.ready = "true";
            controls.hidden = false;
            controls.addEventListener("click", event => {
                const button = event.target.closest("[data-reference-step]");
                if (!button) return;
                index = (index + Number(button.dataset.referenceStep) + images.length) % images.length;
                showReference();
            });
        }
    }

    initializeGalleries(document);

    const filter = document.getElementById("confirmation-search");
    if (!filter) return;
    const select = document.getElementById("confirmation-identity");
    const status = document.getElementById("confirmation-search-status");
    const card = document.getElementById("confirmation-manual-card");
    const options = Array.from(select.options).slice(1);
    let request;

    filter.addEventListener("input", () => {
        const query = filter.value.trim().toLocaleLowerCase();
        const matches = options.filter(option => option.textContent.toLocaleLowerCase().includes(query));
        const active = matches.find(option => option.value === select.value);
        select.replaceChildren(new Option("Choose an identity", ""), ...matches);
        if (active) select.value = active.value;
        else clearCard();
        status.textContent = matches.length ? "" : "No matching identities.";
    });

    function clearCard() {
        request?.abort();
        card.replaceChildren();
        card.removeAttribute("aria-busy");
    }

    select.addEventListener("change", async () => {
        clearCard();
        status.textContent = "";
        if (!select.value) return;
        const controller = new AbortController();
        request = controller;
        card.setAttribute("aria-busy", "true");
        status.textContent = "Loading reference…";
        try {
            const response = await fetch(select.value, {signal: controller.signal});
            if (!response.ok || response.redirected) throw new Error("Identity card unavailable");
            const html = await response.text();
            if (controller.signal.aborted) return;
            card.innerHTML = html;
            initializeGalleries(card);
            status.textContent = "Reference loaded.";
        } catch (error) {
            if (controller.signal.aborted) return;
            status.textContent = "Could not load the reference. Choose the identity again or reload the review.";
            select.value = "";
        } finally {
            if (!controller.signal.aborted) card.removeAttribute("aria-busy");
        }
    });
})();
