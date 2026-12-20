(() => {
    const review = document.querySelector(".pair-review");
    const form = review.querySelector("form");
    const buttons = [...form.querySelectorAll("button")];
    const status = review.querySelector("[role=status]");
    const images = [...review.querySelectorAll("img")];

    function place(element, x, y, width, height) {
        Object.assign(element.style, {
            left: x + "px", top: y + "px", width: width + "px", height: height + "px",
        });
    }

    for (const image of images) {
        const frame = image.parentElement;
        const overlay = frame.querySelector("[data-box]");
        const toggle = frame.closest("figure").querySelector("button");
        const [cx, cy, w, h] = overlay ? JSON.parse(overlay.dataset.box) : [.5, .5, 1, 1];
        let zoom = false;
        function layout() {
            if (!image.naturalWidth) return;
            const scale = Math.min(
                frame.clientWidth / (image.naturalWidth * (zoom ? w * 1.12 : 1)),
                frame.clientHeight / (image.naturalHeight * (zoom ? h * 1.12 : 1))
            );
            const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
            const x = frame.clientWidth / 2 - width * (zoom ? cx : .5);
            const y = frame.clientHeight / 2 - height * (zoom ? cy : .5);
            place(image, x, y, width, height);
            if (overlay) place(overlay, x + width * (cx - w / 2), y + height * (cy - h / 2), width * w, height * h);
        }
        toggle?.addEventListener("click", () => {
            zoom = !zoom;
            toggle.setAttribute("aria-pressed", String(zoom));
            toggle.textContent = zoom ? "Full image" : "Zoom to animal";
            layout();
        });
        image.addEventListener("load", layout);
        new ResizeObserver(layout).observe(frame);
        layout();
    }

    Promise.all(images.map(image => image.decode())).then(() => {
        status.textContent = "";
        buttons.forEach(button => { button.disabled = false; });
    }).catch(() => {
        status.textContent = "An image could not load. Reload the page or choose other observations.";
    });

    const shortcuts = document.getElementById("pair-shortcuts");
    // Each answer loads another page. Respect the preference throughout this tab.
    try {
        shortcuts.checked = sessionStorage.getItem("pair-shortcuts") !== "off";
        shortcuts.addEventListener("change", () => {
            sessionStorage.setItem("pair-shortcuts", shortcuts.checked ? "on" : "off");
        });
    } catch {
        // Storage may be disabled. The checkbox still controls the current pair.
    }
    document.addEventListener("keydown", event => {
        if (!shortcuts.checked || event.defaultPrevented || event.isComposing) return;
        if (event.target !== document.body && !review.contains(event.target)) return;
        if (event.target.isContentEditable || event.target.closest("input, textarea, select, [role=textbox]")) return;
        if (document.querySelector(".offcanvas.show, .offcanvas.showing, .modal.show, dialog[open], .dropdown-menu.show")) return;
        if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
        if (["1", "2", "3"].includes(event.key)) buttons[Number(event.key) - 1].click();
    });
})();
