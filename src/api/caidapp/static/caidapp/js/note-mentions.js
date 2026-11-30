(() => {
    const explicit = /(?:^|[^\p{L}\p{N}])@(?:\{([^}\n]{0,100})|([\p{L}\p{N}_.\/-]*(?: [\p{L}\p{N}_.\/-]+)*))$/u;
    const implicit = /[\p{L}\p{N}_][\p{L}\p{N}_.\/-]*$/u;
    const mentions = /(?<![\p{L}\p{N}])@(?:\{[^{}\r\n]+\}|[\p{L}\p{N}]+(?:[./-][\p{L}\p{N}]+)*)/gu;
    const textStyles = [
        "font", "letter-spacing", "word-spacing", "text-indent", "text-transform", "tab-size", "direction",
    ];

    function mentionQuery(input) {
        if (input.selectionStart !== input.selectionEnd) return null;
        const end = input.selectionStart;
        const beforeCaret = input.value.slice(0, end);
        const marked = explicit.exec(beforeCaret);
        if (marked) {
            const start = marked.index + marked[0].indexOf("@");
            const query = (marked[1] ?? marked[2]).trim();
            if (query.length <= 100) return {start, end, query};
        }
        const word = implicit.exec(beforeCaret);
        if (!word || word[0].length < 3 || beforeCaret[word.index - 1] === "@") return null;
        return {start: word.index, end, query: word[0]};
    }

    function matchTextareaStyle(input, mirror) {
        const style = window.getComputedStyle(input);
        Object.assign(mirror.style, {
            boxSizing: "border-box",
            width: input.clientWidth + parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth) + "px",
            padding: style.padding,
            border: style.border,
            borderColor: "transparent",
            whiteSpace: input.wrap === "off" ? "pre" : "pre-wrap",
            overflowWrap: "break-word",
        });
        textStyles.forEach((property) => mirror.style.setProperty(property, style.getPropertyValue(property)));
        return style;
    }

    function caretLayout(input, index) {
        const mirror = document.createElement("div");
        const style = matchTextareaStyle(input, mirror);
        Object.assign(mirror.style, {position: "fixed", visibility: "hidden", top: "0", left: "0"});
        const marker = document.createElement("span");
        marker.textContent = input.value.slice(index) || "\u200b";
        mirror.append(input.value.slice(0, index), marker);
        document.body.appendChild(mirror);
        const caret = marker.getClientRects()[0];
        const origin = mirror.getBoundingClientRect();
        mirror.remove();
        if (!caret) return null;
        return {
            x: caret.left - origin.left - input.scrollLeft,
            y: caret.top - origin.top - input.scrollTop,
            style,
        };
    }

    function setupEditor(editor) {
        const input = editor.querySelector("textarea");
        const list = editor.querySelector("[data-note-suggestions]");
        const overlay = editor.querySelector("[data-note-overlay]");
        const announcement = editor.querySelector("[data-note-announcement]");
        if (!input || !list || !overlay || !announcement) return;
        const overlayText = overlay.firstElementChild;
        const links = new Map(Object.entries(JSON.parse(editor.dataset.noteLinks || "{}")));
        if (!list.id) list.id = input.id + "-suggestions";
        input.setAttribute("aria-controls", list.id);
        input.setAttribute("aria-autocomplete", "list");

        let timer;
        let pending;
        let position = 0;
        let query;
        let snapshot;
        let current = [];

        function close() {
            window.clearTimeout(timer);
            pending?.abort();
            position = 0;
            current = [];
            input.removeAttribute("aria-activedescendant");
            list.replaceChildren();
            list.hidden = true;
            announcement.textContent = "";
        }

        function positionOverlay() {
            if (overlay.hidden) return;
            matchTextareaStyle(input, overlayText);
            overlay.style.width = overlayText.style.width;
            const style = window.getComputedStyle(input);
            overlay.style.height = input.clientHeight + parseFloat(style.borderTopWidth) + "px";
            overlayText.style.transform = 'translate(' + -input.scrollLeft + 'px, ' + -input.scrollTop + 'px)';
        }

        function renderMentions() {
            const parts = [];
            let cursor = 0;
            function addText(text) {
                const span = document.createElement("span");
                span.textContent = text;
                span.setAttribute("aria-hidden", "true");
                parts.push(span);
            }
            for (const match of input.value.matchAll(mentions)) {
                const token = match[0];
                const link = links.get(token.toLowerCase());
                if (!link) continue;
                addText(input.value.slice(cursor, match.index));
                const element = document.createElement(link.url ? "a" : "span");
                if (link.url) {
                    element.href = link.url;
                    element.target = "_blank";
                    element.rel = "noopener";
                } else {
                    element.className = "note-mention-unresolved";
                    element.tabIndex = 0;
                }
                element.textContent = token;
                element.title = link.tooltip;
                element.setAttribute("aria-label", token + ". " + link.tooltip);
                parts.push(element);
                cursor = match.index + token.length;
            }
            overlay.hidden = parts.length === 0;
            input.classList.toggle("note-mention-source", !overlay.hidden);
            if (!overlay.hidden) addText(input.value.slice(cursor) + "\u200b");
            overlayText.replaceChildren(...parts);
            positionOverlay();
        }

        function placeSuggestions() {
            if (!current.length) return;
            const layout = caretLayout(input, query.end);
            list.hidden = true;
            input.removeAttribute("aria-activedescendant");
            if (!layout) return;

            const {x, y, style} = layout;
            const borderLeft = parseFloat(style.borderLeftWidth);
            const borderTop = parseFloat(style.borderTopWidth);
            const visibleRight = borderLeft + input.clientWidth;
            if (x < borderLeft || x > visibleRight || y < 0 || y >= borderTop + input.clientHeight) {
                return;
            }
            list.style.top = y - 4 + "px";
            list.hidden = false;
            list.style.left = Math.max(0, Math.min(x, input.offsetWidth - list.offsetWidth)) + "px";
            input.setAttribute("aria-activedescendant", current[position].button.id);
        }

        function accept(entry) {
            if (input.value !== snapshot || input.selectionStart !== query.end || input.selectionEnd !== query.end) {
                close();
                return;
            }
            const following = input.value.slice(query.end);
            const suffix = following.match(/^[\p{L}\p{N}_]*(?:[.\/-][\p{L}\p{N}_]+)*/u)[0];
            let end = query.end + suffix.length;
            if (input.value.slice(query.start, query.start + 2) === "@{" && input.value[end] === "}") end += 1;
            const nextCharacter = input.value[end];
            const separator = !nextCharacter || /[\p{L}\p{N}@]/u.test(nextCharacter) ? " " : "";
            input.setRangeText(entry.token + separator, query.start, end, "end");
            close();
            renderMentions();
            input.focus();
            input.dispatchEvent(new Event("change", {bubbles: true}));
        }

        function updateSelection() {
            current.forEach(({button}, index) => {
                button.classList.toggle("active", index === position);
                button.setAttribute("aria-selected", String(index === position));
            });
            placeSuggestions();
            if (!list.hidden) {
                const button = current[position].button;
                if (button.offsetTop < list.scrollTop) {
                    list.scrollTop = button.offsetTop;
                } else if (button.offsetTop + button.offsetHeight > list.scrollTop + list.clientHeight) {
                    list.scrollTop = button.offsetTop + button.offsetHeight - list.clientHeight;
                }
            }
            announcement.textContent = current[position].entry.label + ". Press Enter to insert.";
        }

        function show(entries) {
            for (const entry of entries) {
                for (const token of entry.aliases || [entry.token]) {
                    if (!links.has(token.toLowerCase())) {
                        links.set(token.toLowerCase(), {url: entry.url, tooltip: entry.label});
                    }
                }
            }
            renderMentions();
            if (entries.length === 1 && entries[0].token === snapshot.slice(query.start, query.end)) return;
            current = entries.map((entry, index) => {
                const button = document.createElement("button");
                button.type = "button";
                button.tabIndex = -1;
                button.setAttribute("role", "option");
                button.className = "list-group-item list-group-item-action py-1";
                button.id = list.id + "-" + index;
                button.textContent = entry.label;
                button.addEventListener("mousedown", (event) => event.preventDefault());
                button.addEventListener("click", () => accept(entry));
                list.appendChild(button);
                return {entry, button};
            });
            if (current.length) updateSelection();
        }

        input.addEventListener("input", () => {
            close();
            renderMentions();
            query = mentionQuery(input);
            if (!query) return;
            snapshot = input.value;
            timer = window.setTimeout(async () => {
                const controller = new AbortController();
                pending = controller;
                const url = new URL(editor.dataset.suggestionsUrl, window.location.href);
                url.searchParams.set("q", query.query);
                if (editor.dataset.mediafile) url.searchParams.set("mediafile", editor.dataset.mediafile);
                try {
                    const response = await fetch(url, {signal: controller.signal});
                    if (!response.ok || response.redirected) return;
                    const data = await response.json();
                    if (!controller.signal.aborted && input.value === snapshot &&
                        input.selectionStart === query.end && document.activeElement === input) {
                        show(data.suggestions);
                    }
                } catch (error) {
                    if (error.name !== "AbortError" && pending === controller) close();
                }
            }, 180);
        });

        input.addEventListener("keydown", (event) => {
            if (event.isComposing) return;
            if (event.key === "Escape" && current.length) {
                event.preventDefault();
                close();
            }
            if (!current.length || list.hidden) return;
            if (current.length > 1 && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
                event.preventDefault();
                const step = event.key === "ArrowDown" ? 1 : -1;
                position = (position + step + current.length) % current.length;
                updateSelection();
            } else if ((event.key === "Tab" && !event.shiftKey) || (event.key === "Enter" && !list.hidden)) {
                event.preventDefault();
                accept(current[position].entry);
            } else if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "Enter"].includes(event.key)) {
                close();
            }
        });

        input.addEventListener("click", close);
        function reposition() {
            positionOverlay();
            placeSuggestions();
        }
        input.addEventListener("scroll", reposition);
        new ResizeObserver(reposition).observe(input);
        editor.addEventListener("focusout", (event) => {
            if (!editor.contains(event.relatedTarget)) close();
        });
        renderMentions();
    }

    document.querySelectorAll("[data-note-editor]").forEach(setupEditor);
})();
