(() => {
    const form = document.getElementById("taxon-grid");
    const group = document.getElementById("group");
    if (group) group.addEventListener("change", () => group.form.requestSubmit());
    if (!form) return;

    const cards = [...form.querySelectorAll(".review-card")];
    const page = form.querySelector("#select-page");
    const clear = form.querySelector("#clear");
    const target = form.querySelector("#target");
    const change = form.querySelector("#change");
    const inspector = document.getElementById("inspector");
    const selected = () => [...form.querySelectorAll("input[name=selected]:enabled")];
    const independent = form.dataset.independent === "yes";
    const correction = independent ? "correct_pending" : "correct";
    const assignment = independent ? "defer" : "assign";
    let correcting = false;
    let controller;
    const storageKey = `taxon-review:${form.dataset.reviewer}:${location.pathname}${location.search}`;

    function keepSelection(exclude) {
        try {
            sessionStorage.setItem(storageKey, JSON.stringify({
                ids: selected().filter(input => input.checked && input.value !== exclude).map(input => input.value),
                target: target?.value, correcting, scroll: window.scrollY,
            }));
        } catch { /* Selection can still be reviewed without session storage. */ }
    }

    function restoreSelection() {
        try {
            const state = JSON.parse(sessionStorage.getItem(storageKey));
            sessionStorage.removeItem(storageKey);
            if (!state) return;
            selected().forEach(input => {input.checked = state.ids.includes(input.value);});
            if (target && state.target) choose(state.target);
            correcting = state.correcting;
            update();
            requestAnimationFrame(() => window.scrollTo(0, state.scroll));
        } catch { /* Ignore unavailable or expired browser state. */ }
    }

    function update() {
        if (!page) return;
        const inputs = selected();
        const count = inputs.filter(input => input.checked).length;
        if (!count) correcting = false;
        page.disabled = !inputs.length;
        page.checked = count > 0 && count === inputs.length;
        page.indeterminate = count > 0 && !page.checked;
        clear.hidden = !count;
        const name = target?.value && (correcting || !change) ? target.selectedOptions[0].text : "";
        form.querySelector("#selection").textContent = count + " selected" + (name ? " · " + name : "");
        if (change) {
            change.disabled = !count;
            change.textContent = correcting ? "Cancel" : "Change taxon";
            form.querySelector("#target-wrap").hidden = !correcting;
        }
        for (const button of form.querySelectorAll("[name=grid_action]")) {
            button.dataset.label ||= button.textContent;
            button.textContent = button.dataset.label + (count ? ` (${count})` : "");
            if (change) button.hidden = (button.value === "verify") === correcting;
            const needsTaxon = ["assign", "defer", correction].includes(button.value);
            button.disabled = !count || (needsTaxon && !name) || (["defer", "correct_pending"].includes(button.value) && name.split(" (")[0] === "Animalia");
        }
    }

    if (target && window.jQuery?.fn.select2) {
        window.jQuery(target).select2({width: "100%", placeholder: "Search taxa", allowClear: true})
            .on("change", update);
        const selection = target.nextElementSibling.querySelector(".select2-selection");
        selection.setAttribute("aria-labelledby", "target-label select2-target-container");
    }
    function choose(value) {
        target.value = value;
        target.dispatchEvent(new Event("change", {bubbles: true}));
    }
    for (const button of form.querySelectorAll("[data-suggest]")) {
        button.addEventListener("click", () => choose(button.dataset.suggest));
    }
    change?.addEventListener("click", () => {
        correcting = !correcting;
        change.before(form.querySelector("#target-wrap"));
        choose("");
        update();
        if (correcting) {
            if (window.jQuery?.fn.select2) window.jQuery(target).select2("open");
            else target.focus();
        }
    });
    function selectPage(on) {
        selected().forEach(input => {input.checked = on;});
        if (!on) correcting = false;
        update();
    }
    page?.addEventListener("change", () => selectPage(page.checked));
    clear?.addEventListener("click", () => selectPage(false));
    form.addEventListener("change", update);
    form.addEventListener("submit", () => keepSelection());
    window.addEventListener("pageshow", event => {
        if (event.persisted) selectPage(false);
        restoreSelection();
        update();
    });
    update();

    const frames = form.querySelectorAll(".review-image");
    const observer = window.ResizeObserver && new ResizeObserver(entries => {
        for (const entry of entries) syncObservationMediaPreview(entry.target);
    });
    for (const frame of frames) {
        const image = frame.querySelector("img");
        if (!image) continue;
        const failed = () => {
            const input = frame.closest(".review-tile").querySelector("input");
            if (input) input.disabled = true;
            frame.textContent = "Preview unavailable";
            frame.closest(".review-card").classList.add("unavailable");
            update();
        };
        image.addEventListener("load", () => syncObservationMediaPreview(frame));
        image.addEventListener("error", failed);
        if (image.complete && !image.naturalWidth) failed();
        else syncObservationMediaPreview(frame);
        observer?.observe(frame);
    }
    for (const toggle of form.querySelectorAll("[data-crop]")) {
        toggle.addEventListener("click", () => {
            for (const button of form.querySelectorAll("[data-crop]")) {
                button.classList.toggle("is-current", button === toggle);
                button.setAttribute("aria-pressed", String(button === toggle));
            }
            for (const frame of frames) {
                frame.classList.toggle("observation-preview-crop", !!frame.dataset.bboxX && toggle.dataset.crop === "yes");
                syncObservationMediaPreview(frame);
            }
        });
    }

    function position(box, coords) {
        const [x, y, right, bottom] = coords;
        Object.assign(box.style, {left: x * 100 + "%", top: y * 100 + "%",
            width: (right - x) * 100 + "%", height: (bottom - y) * 100 + "%"});
    }

    function inspect(index) {
        controller?.abort();
        controller = new AbortController();
        const card = cards[index];
        const input = card.querySelector("input:enabled");
        inspector.replaceChildren(card.querySelector("template").content.cloneNode(true));
        inspector.querySelector("[data-close]").onclick = () => inspector.close();
        for (const box of inspector.querySelectorAll("[data-coords]")) {
            position(box, JSON.parse("[" + box.dataset.coords + "]"));
        }
        const pick = inspector.querySelector("[data-pick]");
        if (pick) {
            pick.hidden = !input;
            pick.textContent = input?.checked ? "Deselect" : "Select";
            pick.onclick = () => {input.click(); inspector.close();};
        }
        const individual = inspector.querySelector("[data-individual-review]");
        if (individual) {
            individual.hidden = !!input;
            individual.addEventListener("click", () => keepSelection(card.dataset.key));
        }
        const decide = inspector.querySelector("[data-decide]");
        if (decide) {
            const action = form.dataset.mode === "verify" ? (correcting ? correction : "verify") :
                form.dataset.mode === "absence" ? "empty" : assignment;
            if (action === correction) decide.textContent = independent ? "Correct for review" : "Correct and verify";
            if ([assignment, correction].includes(action)) {
                decide.disabled = !target?.value;
                if (target?.value) decide.textContent += ` · ${target.selectedOptions[0].text}`;
            }
            const preview = inspector.querySelector(".inspector-image img, video");
            if (preview) {
                const hasTarget = !decide.disabled;
                const ready = () => {
                    decide.disabled = !hasTarget || !(preview instanceof HTMLVideoElement ? preview.readyState : preview.naturalWidth);
                };
                preview.addEventListener("load", ready);
                preview.addEventListener("loadeddata", ready);
                preview.addEventListener("error", () => {decide.disabled = true;});
                ready();
            }
            decide.onclick = () => {
                keepSelection(card.dataset.key);
                const decision = document.createElement("form");
                decision.method = "post";
                for (const [name, value] of Object.entries({
                    csrfmiddlewaretoken: form.elements.csrfmiddlewaretoken.value,
                    snapshot: form.elements.snapshot.value, selected: card.dataset.key,
                    grid_action: action, target: target?.value || "", single_review: "1"
                })) {
                    const field = document.createElement("input");
                    Object.assign(field, {type: "hidden", name, value});
                    decision.append(field);
                }
                inspector.append(decision);
                decision.requestSubmit();
            };
        }
        const detection = inspector.querySelector("[data-detect]");
        if (detection) detection.onclick = () => detect(card.dataset.key, detection, controller.signal);
        const nav = document.createElement("div");
        nav.className = "review-row review-pages";
        for (const offset of [-1, 1]) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "observation-button";
            button.textContent = offset < 0 ? "Previous" : "Next";
            button.disabled = !cards[index + offset];
            button.onclick = () => inspect(index + offset);
            nav.append(button);
        }
        inspector.append(nav);
        if (!inspector.open) inspector.showModal();
        inspector.querySelector("[data-close]").focus();
    }
    cards.forEach((card, index) => {
        card.querySelector(".review-inspect").onclick = () => inspect(index);
        card.querySelector("label").addEventListener("click", () => {
            if (!card.querySelector("input:enabled")) inspect(index);
        });
    });
    inspector.addEventListener("close", () => {
        controller.abort();
        inspector.replaceChildren();
    });

    async function detect(key, button, signal) {
        const output = inspector.querySelector("[data-results]");
        const stage = inspector.querySelector(".inspector-image");
        button.disabled = true;
        output.textContent = "Detecting animals…";
        try {
            const response = await fetch(button.dataset.detect, {
                method: "POST", headers: {"X-CSRFToken": form.elements.csrfmiddlewaretoken.value}, signal
            });
            if (!response.ok) throw new Error("Cannot start detection. Check image access and retry.");
            const job = await response.json();
            for (let attempt = 0; attempt < 80; attempt++) {
                const poll = await fetch(job.url, {signal});
                if (!poll.ok) throw new Error("Cannot load detections. Try again.");
                const result = await poll.json();
                if (signal.aborted) return;
                if (result.status === "queued") {
                    await new Promise(resolve => setTimeout(resolve, 1500));
                    continue;
                }
                if (result.status !== "succeeded") throw new Error(result.message || "Detection failed.");
                if (!result.detections.length) {
                    output.textContent = "No animals detected. Check the image before confirming absence.";
                    return;
                }
                showProposals(key, button, job.job, result.detections, output, stage);
                return;
            }
            output.textContent = "Detection is still running. Check again in a moment.";
        } catch (error) {
            if (!signal.aborted) output.textContent = error.message;
        } finally {
            button.disabled = false;
        }
    }

    function showProposals(key, button, job, detections, output, stage) {
        button.hidden = true;
        output.textContent = "Dashed boxes are suggestions. Existing observations stay unchanged unless you replace a box.";
        const apply = document.createElement("form");
        apply.method = "post";
        apply.className = "proposal-list";
        for (const [name, value] of Object.entries({
            csrfmiddlewaretoken: form.elements.csrfmiddlewaretoken.value,
            snapshot: form.elements.snapshot.value, selected: key, grid_action: "boxes", job
        })) {
            const field = document.createElement("input");
            Object.assign(field, {type: "hidden", name, value});
            apply.append(field);
        }
        const controls = [];
        detections.forEach(({bbox, confidence}, index) => {
            const box = document.createElement("span");
            box.className = "review-box proposal";
            box.textContent = "P" + (index + 1);
            position(box, bbox);
            stage.append(box);
            const label = document.createElement("label");
            label.textContent = box.textContent + " · " + Math.round(confidence * 100) + "%";
            const select = document.createElement("select");
            select.className = "form-select";
            select.add(new Option("Ignore", ""));
            select.add(new Option("Add observation", "add"));
            if (button.dataset.existing === "yes") select.add(new Option("Use for this observation", "replace"));
            controls.push({box, select});
            label.append(select);
            apply.append(label);
        });
        const save = document.createElement("button");
        save.className = "observation-button is-primary";
        save.textContent = "Save selected boxes";
        save.disabled = true;
        const cancel = document.createElement("button");
        cancel.className = "observation-button";
        cancel.type = "button";
        cancel.textContent = "Discard";
        cancel.onclick = () => {
            controls.forEach(({box}) => box.remove());
            output.replaceChildren();
            button.hidden = false;
        };
        apply.onchange = () => {
            const replacing = controls.some(({select}) => select.value === "replace");
            controls.forEach(({box, select}) => {
                box.classList.toggle("active", !!select.value);
                if (select.options[2]) select.options[2].disabled = replacing && select.value !== "replace";
            });
            save.disabled = !controls.some(({select}) => select.value);
        };
        apply.addEventListener("formdata", event => controls.forEach(({select}, index) => {
            if (select.value) event.formData.append(select.value, String(index));
        }));
        apply.addEventListener("submit", () => keepSelection(key));
        apply.append(cancel, save);
        output.append(apply);
    }
})();
