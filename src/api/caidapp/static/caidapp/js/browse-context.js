// History owns the state of a single results page. Only a layout link or a
// detail link with an explicit return URL can carry it to another entry.
(() => {
    const {scope, page} = document.currentScript.dataset;
    const storageKey = 'wildlife:browse';
    const route = location.pathname + location.search;
    const items = [...document.querySelectorAll('[data-browse-item]')];
    const boxes = [...document.querySelectorAll(
        '.js-observation-checkbox, .js-mediafile-checkbox, .js-sequence-checkbox, .js-identity-checkbox'
    )];
    const all = document.querySelector('#observation-select-all-filtered, #select-all-filtered');
    const total = all?.dataset.total ?? all?.dataset.matchingCount;
    const boxKey = box => [box.name, box.value, box.dataset.mediafileCount].join(':');
    const panels = ['view-options', 'observation-filters', 'media-browser-filters', 'identity-filters'];
    const toggles = '.js-toggle-observation-group, .js-toggle-observation-list-group, .js-toggle-sequence';
    const groupId = button => button.dataset.groupId || button.dataset.sequenceId;
    let destination;

    function snapshot() {
        // Anchor to a record rather than a pixel offset when the grid reflows.
        let anchor;
        if (window.scrollY > 0) {
            for (const item of items) {
                const rect = item.getBoundingClientRect();
                if (rect.height && rect.bottom > 72 && rect.top < innerHeight) {
                    anchor = {id: item.dataset.browseItem, top: rect.top};
                    break;
                }
            }
        }
        return {
            scope, page, route, anchor, y: window.scrollY,
            checked: boxes.filter(box => box.checked && !box.disabled).map(boxKey),
            all: all?.checked, total,
            expanded: [...document.querySelectorAll(toggles)]
                .filter(button => button.getAttribute('aria-expanded') === 'true').map(groupId),
            panels: panels.filter(id => document.getElementById(id)?.classList.contains('show')),
        };
    }

    document.addEventListener('click', event => {
        destination = null;
        const link = event.target.closest('a[href]');
        if (!link || link.target || event.defaultPrevented || event.button || event.ctrlKey ||
            event.metaKey || event.shiftKey || event.altKey || link.origin !== location.origin) return;
        const url = new URL(link.href);
        if (link.hasAttribute('data-browse-view') && url.pathname === location.pathname) {
            destination = {target: url.pathname + url.search, mode: "layout"};
        } else if (url.searchParams.get('next')?.split('#')[0] === route) {
            destination = {target: route, mode: "detail", from: url.pathname};
        }
    });
    document.addEventListener('submit', () => { destination = null; });

    window.addEventListener('pagehide', () => {
        const state = snapshot();
        try {
            history.replaceState({...history.state, browse: state}, '');
        } catch { /* Navigation still works without history storage. */ }
        if (destination) {
            try {
                sessionStorage.setItem(storageKey, JSON.stringify({...destination, state, time: Date.now()}));
            } catch { /* Storage may be unavailable in private browsing. */ }
        }
        destination = null;
    });

    function restore(state, mode) {
        if (!state || state.scope !== scope || state.page !== page) return;
        const checked = new Set(state.checked);
        // Never inject hidden IDs or select a record that is no longer editable.
        boxes.forEach(box => { box.checked = !box.disabled && checked.has(boxKey(box)); });
        if (all) all.checked = Boolean(mode !== "detail" && state.all && state.total === total);
        for (const id of state.panels) {
            document.getElementById(id)?.classList.add('show');
            const button = document.querySelector('[data-bs-target="#' + id + '"]');
            button?.classList.remove('collapsed');
            button?.setAttribute('aria-expanded', 'true');
        }
        document.dispatchEvent(new CustomEvent('browse:restore', {detail: state}));
        if (document.querySelector('[aria-invalid="true"]')) return;
        requestAnimationFrame(() => {
            const item = mode === "layout" && state.anchor && items.find(node =>
                node.dataset.browseItem === state.anchor.id && node.getClientRects().length);
            const top = item ? window.scrollY + item.getBoundingClientRect().top - state.anchor.top : state.y;
            window.scrollTo({top, behavior: 'instant'});
        });
    }

    window.addEventListener('pageshow', event => {
        let transfer;
        try {
            transfer = JSON.parse(sessionStorage.getItem(storageKey));
            sessionStorage.removeItem(storageKey);
        } catch { /* Use the history entry alone. */ }
        const previous = history.state?.browse;
        if (event.persisted || performance.getEntriesByType('navigation')[0]?.type === 'back_forward') {
            if (previous?.route === route) restore(previous, "history");
        } else if (transfer?.target === route && Date.now() - transfer.time < 30 * 60 * 1000) {
            // Do not revive a selection after an unrelated visit to the catalog.
            if (transfer.from && (!document.referrer || new URL(document.referrer).pathname !== transfer.from)) return;
            restore(transfer.state, transfer.mode);
        }
    });
})();
