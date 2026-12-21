(() => {
    const evidence = JSON.parse(document.getElementById('duplicate-evidence')?.textContent || '{}') || {};
    const bboxData = JSON.parse(document.getElementById('duplicate-bboxes')?.textContent || '{}');
    const boxesFor = image => image.dataset.boxes ? JSON.parse(image.dataset.boxes) : bboxData[image.dataset.mediaId] || [];

    // Draw originals and normalized annotations with the same transform in every pane.
    function draw(canvas, source, image, view) {
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (!w || !h || !image.naturalWidth || !image.naturalHeight) return;
        const dpr = window.devicePixelRatio || 1;
        const width = Math.round(w * dpr), height = Math.round(h * dpr);
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const scale = Math.min(w / image.naturalWidth, h / image.naturalHeight) * (view?.zoom || 1);
        const iw = image.naturalWidth * scale, ih = image.naturalHeight * scale;
        const ox = w / 2 - iw * (view?.x ?? .5), oy = h / 2 - ih * (view?.y ?? .5);
        if (view) {
            ctx.drawImage(image, ox, oy, iw, ih);
            if (!view.boxes) return;
        }
        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, iw, ih);
        ctx.clip();
        for (const [x, y, bw, bh] of boxesFor(source)) {
            const left = ox + (x - bw / 2) * iw, top = oy + (y - bh / 2) * ih;
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 4;
            ctx.strokeRect(left, top, bw * iw, bh * ih);
            ctx.strokeStyle = '#dc3545';
            ctx.lineWidth = 2;
            ctx.strokeRect(left, top, bw * iw, bh * ih);
        }
        if (evidence.polygon && Number(source.dataset.mediaId) === evidence.source_id) {
            ctx.strokeStyle = '#ff9900';
            ctx.lineWidth = 3;
            ctx.beginPath();
            evidence.polygon.forEach(([x, y], i) => ctx[i ? 'lineTo' : 'moveTo'](ox + x * iw, oy + y * ih));
            ctx.closePath();
            ctx.stroke();
        }
        ctx.restore();
    }

    function initialize() {
        for (const image of document.querySelectorAll('.duplicate-image')) {
            const canvas = image.nextElementSibling;
            if (!canvas?.matches('.duplicate-canvas')) continue;
            const paint = () => draw(canvas, image, image);
            image.addEventListener('load', paint);
            new ResizeObserver(paint).observe(image);
            if (image.complete) paint();
        }
    }
    initialize();
    document.addEventListener('workspace:refreshed', initialize);

    const dialog = document.getElementById('duplicate-zoom');
    if (!dialog) return;
    const grid = dialog.querySelector('.duplicate-zoom-grid');
    const boxes = dialog.querySelector('input');
    const view = {zoom: 1, x: .5, y: .5, boxes: true};
    let panes = [], pending = false;
    const clamp = (n, low, high) => Math.min(high, Math.max(low, n));

    function render() {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => {
            pending = false;
            if (!dialog.open) return;
            dialog.querySelector('output').textContent = Math.round(view.zoom * 100) + '%';
            grid.classList.toggle('is-zoomed', view.zoom > 1);
            for (const pane of panes) draw(pane.canvas, pane.source, pane.image, view);
        });
    }

    function layout() {
        const count = grid.childElementCount;
        if (!dialog.open || !count) return;
        const columns = clamp(Math.round(Math.sqrt(count * grid.clientWidth / grid.clientHeight / 1.4)), 1, count);
        grid.style.gridTemplateColumns = 'repeat(' + columns + ', minmax(0, 1fr))';
        grid.style.gridTemplateRows = 'repeat(' + Math.ceil(count / columns) + ', minmax(9rem, 1fr))';
        render();
    }
    new ResizeObserver(layout).observe(grid);

    function move(zoom, x, y) {
        view.zoom = zoom;
        const edge = .5 / zoom;
        view.x = clamp(x, edge, 1 - edge);
        view.y = clamp(y, edge, 1 - edge);
        render();
    }

    // Positions are relative to the fitted image, excluding letterboxing.
    function interact(pane, factor, from, to = from) {
        const rect = pane.canvas.getBoundingClientRect();
        const {naturalWidth: w, naturalHeight: h} = pane.image;
        if (!w || !h) return;
        const fit = Math.min(rect.width / w, rect.height / h);
        const zoom = clamp(view.zoom * factor, 1, 16);
        const shift = (before, after, middle) => (before - middle) / view.zoom - (after - middle) / zoom;
        move(zoom,
            view.x + shift(from.x, to.x, rect.left + rect.width / 2) / (fit * w),
            view.y + shift(from.y, to.y, rect.top + rect.height / 2) / (fit * h));
    }

    function bindGestures(pane) {
        const canvas = pane.canvas;
        const pointers = new Map();
        const point = e => ({x: e.clientX, y: e.clientY});
        function gesture() {
            const [a, b] = pointers.values();
            if (!b) return {...a, distance: 1};
            return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y))};
        }
        canvas.addEventListener('wheel', event => {
            event.preventDefault();
            const delta = event.deltaY * (event.deltaMode ? 16 : 1);
            interact(pane, Math.exp(-delta * (event.ctrlKey ? .01 : .002)), point(event));
        }, {passive: false});
        canvas.ondblclick = e => interact(pane, view.zoom === 1 ? 2 : 1 / view.zoom, point(e));
        canvas.onpointerdown = e => {
            if (e.button !== 0 || pointers.size >= 2) return;
            canvas.setPointerCapture(e.pointerId);
            pointers.set(e.pointerId, point(e));
        };
        canvas.onpointermove = e => {
            if (!pointers.has(e.pointerId)) return;
            const before = gesture();
            pointers.set(e.pointerId, point(e));
            const after = gesture();
            interact(pane, after.distance / before.distance, before, after);
        };
        canvas.onlostpointercapture = e => pointers.delete(e.pointerId);
    }

    function createPane(card, index) {
        const source = card.querySelector('.duplicate-image');
        const figure = document.createElement('figure');
        const caption = document.createElement('figcaption');
        const canvas = document.createElement('canvas');
        const label = 'File ' + (index + 1);
        caption.textContent = label;
        figure.append(caption, canvas);
        grid.append(figure);
        if (!source) {
            caption.textContent += ' · Preview unavailable';
            return;
        }
        const pane = {source, canvas, image: source};
        panes.push(pane);
        const selected = card.querySelector('[data-keeper]')?.checked ?? card.dataset.role === 'keep';
        caption.textContent += (selected ? ' · Keep · ' : ' · ') + source.alt;
        caption.title = caption.textContent;
        figure.classList.toggle('is-kept', selected);
        bindGestures(pane);
        const image = new Image();
        image.onload = () => {
            pane.image = image;
            render();
        };
        image.onerror = () => {
            if (image.src !== source.src) image.src = source.src;
            else caption.textContent += ' · Preview unavailable';
        };
        image.src = source.dataset.fullSrc || source.src;
    }

    document.addEventListener('click', event => {
        const trigger = event.target.closest('[data-zoom-group]');
        if (!trigger) return;
        const group = trigger.closest('.duplicate-proposal') || document.querySelector('.duplicate-review-pair');
        group.querySelectorAll('.duplicate-members > li, .duplicate-card').forEach(createPane);
        dialog.showModal();
        layout();
        move(1, .5, .5);
    });
    dialog.onclose = () => {
        grid.replaceChildren();
        panes = [];
    };
    dialog.querySelector('[data-close]').onclick = () => dialog.close();
    dialog.querySelector('[data-fit]').onclick = () => move(1, .5, .5);
    dialog.querySelector('[data-in]').onclick = () => move(Math.min(16, view.zoom * 1.5), view.x, view.y);
    dialog.querySelector('[data-out]').onclick = () => move(Math.max(1, view.zoom / 1.5), view.x, view.y);
    boxes.onchange = () => {
        view.boxes = boxes.checked;
        render();
    };
})();
