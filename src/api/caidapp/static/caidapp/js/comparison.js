/* Two independent, read-only comparison panels. */
(() => {
  'use strict';
  const app = document.getElementById('comparison-app');
  if (!app) return;
  const kinds = {observation: 'Observation', mediafile: 'Media file', identity: 'Identity', album: 'Album'};
  const panels = {};
  const pageSize = 24;
  let syncingTray = false;
  let sharedView = 'full', sharedZoom = 1;
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
  const query = (p, selector) => p.el.querySelector(selector);
  const selected = p => p.items.find(item => String(item.id) === String(p.itemId));
  const sameSource = (a, b) => (!a && !b) || (a && b && a.kind === b.kind && String(a.id) === String(b.id));

  function updatePairActions() {
    const form = document.getElementById('comparison-exclude-form');
    const preview = document.getElementById('comparison-merge-preview');
    const a = panels.a?.data?.source, b = panels.b?.data?.source;
    const available = a?.kind === 'identity' && b?.kind === 'identity' && String(a.id) !== String(b.id);
    if (preview) {
      preview.hidden = !available;
      preview.removeAttribute('href');
      if (available) {
        const url = new URL(preview.dataset.urlTemplate, location.origin);
        url.pathname = url.pathname.replace(/\/0\/0\/$/, '/' + a.id + '/' + b.id + '/');
        url.searchParams.set('next', location.pathname + location.search);
        preview.href = url.pathname + url.search;
      }
    }
    if (form) form.hidden = !available;
    const pairActions = document.getElementById('comparison-pair-actions');
    if (pairActions) pairActions.hidden = !available;
    if (form && available) {
      form.elements.excluded_suggestion.value = a.id + '|' + b.id;
      form.elements.next.value = location.pathname + location.search;
    }
  }

  function saveURL(p) {
    const params = new URLSearchParams(location.search);
    for (const key of ['kind', 'id', 'mode', 'page', 'item']) params.delete(p.slot + '_' + key);
    if (p.source) {
      const values = {kind: p.source.kind, id: p.source.id, mode: p.mode, page: p.page, item: p.itemId};
      for (const [key, value] of Object.entries(values)) {
        if (value != null) params.set(p.slot + '_' + key, value);
      }
    }
    history.replaceState(null, '', location.pathname + (params.size ? '?' + params : '') + location.hash);
  }

  function syncTray(p) {
    if (!window.ComparisonTray) return;
    syncingTray = true;
    try { window.ComparisonTray.setSlot(p.slot, p.source); }
    finally { syncingTray = false; }
  }

  function resetView(p) {
    p.view = sharedView;
    p.zoom = sharedZoom;
    p.panX = p.panY = 0;
    p.drag = null;
  }

  function hasBox(item) {
    return item?.media_type !== 'video' && item?.bbox?.length === 4
      && item.bbox.every(Number.isFinite) && item.bbox[2] > 0 && item.bbox[3] > 0;
  }

  function updateSharedControls() {
    const items = Object.values(panels).map(selected).filter(Boolean);
    const imageAvailable = items.some(item => item.media_type !== 'video');
    const both = panels.a?.source && panels.b?.source;
    app.querySelector('.comparison-toolbar').hidden = !imageAvailable && !both;
    app.querySelector('.review-eyebrow').textContent = items.length === 2 ? 'Both panels' : 'View';
    const crop = app.querySelector('.js-comparison-crop');
    if (crop) {
      crop.disabled = sharedView !== 'crop' && !items.some(hasBox);
      crop.hidden = crop.disabled || !imageAvailable;
      crop.textContent = sharedView === 'crop' ? 'Full media file' : 'Zoom to observation';
      crop.setAttribute('aria-pressed', String(sharedView === 'crop'));
      crop.classList.toggle('active', sharedView === 'crop');
    }
    for (const [selector, disabled] of [
      ['.js-comparison-zoom-out', !imageAvailable || sharedZoom <= .5],
      ['.js-comparison-zoom-in', !imageAvailable || sharedZoom >= 12],
      ['.js-comparison-reset', !imageAvailable]
    ]) {
      const button = app.querySelector(selector);
      if (button) { button.disabled = disabled; button.hidden = !imageAvailable; }
    }
  }

  function renderSharedView() {
    for (const p of Object.values(panels)) {
      resetView(p);
      if (selected(p)?.media_type !== 'video') renderViewer(p);
    }
    updateSharedControls();
  }

  function zoomBoth(factor) {
    sharedZoom = Math.min(12, Math.max(.5, sharedZoom * factor));
    for (const p of Object.values(panels)) {
      p.zoom = sharedZoom;
      positionImage(p);
    }
    updateSharedControls();
  }

  function stopLoad(p) {
    p.abort?.abort();
    p.generation++;
  }

  function setSource(p, source, user = false) {
    stopLoad(p);
    p.changing = false;
    p.source = source ? {kind: source.kind, id: String(source.id), label: source.label || ''} : null;
    p.mode = 'mediafiles';
    p.page = 1;
    p.itemId = null;
    p.items = [];
    p.data = null;
    p.error = '';
    p.loading = false;
    resetView(p);
    saveURL(p);
    if (user) syncTray(p);
    if (p.source) load(p);
    else render(p);
  }

  async function load(p, preferLast = false) {
    stopLoad(p);
    const generation = p.generation;
    const desiredItem = p.itemId;
    p.items = [];
    p.data = null;
    p.error = '';
    p.loading = true;
    resetView(p);
    render(p);
    p.abort = new AbortController();
    const params = new URLSearchParams({kind: p.source.kind, id: p.source.id, mode: p.mode, page: p.page});
    try {
      const response = await fetch(app.dataset.sourceUrl + '?' + params, {
        signal: p.abort.signal, headers: {Accept: 'application/json'}
      });
      if (!response.ok) throw new Error(response.status === 404
        ? 'This source or page is unavailable.' : 'Could not load this source. Please try again.');
      const data = await response.json();
      if (generation !== p.generation) return;
      p.data = data;
      p.items = data.items || [];
      p.page = data.page;
      p.source.label = data.source.label;
      const item = p.items.find(i => String(i.id) === String(desiredItem))
        || (preferLast ? p.items.at(-1) : p.items[0]);
      p.itemId = item ? String(item.id) : null;
      p.loading = false;
      saveURL(p);
      syncTray(p);
      render(p);
    } catch (error) {
      if (error.name === 'AbortError' || generation !== p.generation) return;
      p.loading = false;
      p.itemId = null;
      p.error = error instanceof SyntaxError ? 'Session expired or invalid response. Reload and sign in again.' : error.message;
      render(p);
    }
  }

  function render(p) {
    p.el.dataset.kind = p.source?.kind || '';
    if (p.source && !p.changing) query(p, '.js-kind').value = p.source.kind;
    const change = query(p, '.js-change-source');
    change.hidden = !p.source;
    change.textContent = p.changing ? 'Cancel' : 'Change';
    change.setAttribute('aria-expanded', String(!!p.changing));
    query(p, '.comparison-source-form').hidden = !!p.source && !p.changing;
    query(p, '.js-mode').value = p.mode;
    query(p, '.js-clear-source').hidden = !p.source;
    const sources = Object.values(panels).filter(panel => panel.source).length;
    app.querySelector('.js-comparison-clear').hidden = sources < 2;
    app.querySelector('.comparison-instructions').hidden = sources === 2;
    query(p, '.comparison-source-meta').hidden = !p.source;
    query(p, '.comparison-source-meta').innerHTML = p.data
      ? escape(kinds[p.source.kind]) + ': <a href="' + escape(p.data.source.detail_url) + '">'
        + escape(p.data.source.label) + '</a>'
        + (p.data.source.description ? ' · ' + escape(p.data.source.description) : '')
        + (p.data.source.mediafile_count != null ? ' · ' + p.data.source.mediafile_count + ' media files' : '')
      : escape(p.source?.label || (p.source ? kinds[p.source.kind] + ' ' + p.source.id : 'Choose a source, or add items while browsing.'));
    const status = query(p, '.comparison-status');
    status.classList.toggle('text-danger', !!p.error);
    status.textContent = p.error || '';
    if (p.error) {
      const retry = document.createElement('button');
      retry.className = 'btn btn-sm btn-outline-secondary ms-2';
      retry.type = 'button';
      retry.textContent = 'Retry';
      retry.onclick = () => load(p);
      status.append(retry);
    }
    const gallery = query(p, '.comparison-gallery');
    gallery.hidden = p.items.length < 2;
    gallery.innerHTML = p.items.map(item =>
      '<button type="button" class="comparison-thumb ' + (String(item.id) === String(p.itemId) ? 'is-selected' : '')
      + '" data-item="' + escape(item.id) + '" title="' + escape(item.label) + '" aria-label="' + escape(item.label)
      + '" aria-pressed="' + (String(item.id) === String(p.itemId)) + '">'
      + (item.thumbnail_url ? '<img loading="lazy" src="' + escape(item.thumbnail_url) + '" alt="">' : '<span>No preview</span>')
      + (item.media_type === 'video' ? '<span class="badge text-bg-dark">Video</span>' : '') + '</button>'
    ).join('');
    renderNavigation(p);
    renderViewer(p);
    updatePairActions();
  }

  function renderNavigation(p) {
    const container = query(p, '.comparison-pagination');
    container.hidden = !p.data || p.data.count < 2 || !p.items.length;
    if (container.hidden) return;
    const index = p.items.findIndex(item => String(item.id) === String(p.itemId));
    query(p, '.js-prev-item').disabled = p.page === 1 && index === 0;
    query(p, '.js-next-item').disabled = p.page === p.data.num_pages && index === p.items.length - 1;
    query(p, '.comparison-position').textContent = ((p.page - 1) * pageSize + index + 1) + ' / ' + p.data.count;
  }

  function chooseItem(p, id) {
    p.itemId = String(id);
    resetView(p);
    saveURL(p);
    render(p);
  }

  function changePage(p, page, preferLast = false) {
    if (p.loading || !p.data || page < 1 || page > p.data.num_pages) return;
    p.page = page;
    p.itemId = null;
    load(p, preferLast);
  }

  function moveItem(p, direction) {
    if (p.loading || !p.items.length) return;
    const index = p.items.findIndex(item => String(item.id) === String(p.itemId)) + direction;
    if (index >= 0 && index < p.items.length) chooseItem(p, p.items[index].id);
    else changePage(p, p.page + direction, direction < 0);
  }

  function renderViewer(p) {
    const item = selected(p);
    renderRelatedSources(p, item);
    const viewer = query(p, '.comparison-viewer');
    const video = item?.media_type === 'video';
    const validBox = hasBox(item);
    p.view = sharedView === 'crop' && validBox ? 'crop' : 'full';
    p.zoom = sharedZoom;
    updateSharedControls();
    const actionsToggle = query(p, '.js-item-actions-toggle');
    const actionsMenu = query(p, '.js-item-actions');
    const actions = item ? [
      item.observation_edit_url && ['Edit observation', item.observation_edit_url],
      item.mediafile_edit_url && ['Edit media file', item.mediafile_edit_url],
      !item.mediafile_edit_url && item.mediafile_url && ['View media file', item.mediafile_url],
      item.identity_url && ['Edit identity', item.identity_url],
      item.locality_url && ['Edit locality', item.locality_url]
    ].filter(Boolean) : [];
    actionsToggle.hidden = !actions.length;
    actionsToggle.disabled = !actions.length;
    query(p, '.comparison-viewer-controls').hidden = !item;
    actionsMenu.innerHTML = actions.map(action => '<li><a class="dropdown-item" href="' + escape(action[1]) + '">'
      + escape(action[0]) + '</a></li>').join('');
    query(p, '.comparison-item-meta').textContent = '';
    viewer.hidden = !item && (!p.source || !!p.error);
    viewer.tabIndex = item ? 0 : -1;
    if (!item) {
      viewer.innerHTML = '<div class="comparison-viewer-empty">' + (p.loading ? 'Loading media…' : p.error
        ? 'No media to display.' : p.source ? 'No items in this source.' : 'Add an item or choose a source above.') + '</div>';
      return;
    }
    const url = video ? item.media_url : item.image_url || item.media_url;
    if (!url) viewer.innerHTML = '<div class="comparison-viewer-empty">Media file unavailable.</div>';
    else viewer.innerHTML = video
      ? '<video controls preload="metadata" src="' + escape(url) + '"></video>'
      : '<img draggable="false" src="' + escape(url) + '" alt="' + escape(item.label) + '">'
        + (validBox && p.view === 'full' ? '<span class="comparison-bbox"></span>' : '');
    query(p, '.comparison-item-meta').innerHTML =
      (item.detail_url ? '<a href="' + escape(item.detail_url) + '">' + escape(item.label) + '</a>' : escape(item.label))
      + (item.identity_label ? ' · Identity: ' + (item.identity_url ? '<a href="' + escape(item.identity_url) + '">'
        + escape(item.identity_label) + '</a>' : escape(item.identity_label)) : '')
      + (item.is_placeholder ? '<span class="d-block">No-detection placeholder</span>' : '');
    const image = viewer.querySelector('img');
    if (image) {
      image.onload = () => positionImage(p);
      image.onerror = () => {
        if (image.isConnected) viewer.innerHTML = '<div class="comparison-viewer-empty">Media file could not be loaded.</div>';
      };
      if (image.complete) positionImage(p);
    }
  }

  function renderRelatedSources(p, item) {
    const container = query(p, '.comparison-related-sources');
    const groups = Object.entries({identities: 'Identities', albums: 'Albums'}).filter(([key]) =>
      item?.related_sources?.[key]?.length);
    query(p, '.comparison-related').hidden = !groups.length;
    container.innerHTML = groups.map(([key, label]) => {
      const sources = item.related_sources[key];
      return '<div>' + label + ': ' + sources.map(source =>
        '<span class="d-inline-block me-2"><a href="' + escape(source.detail_url) + '">' + escape(source.label) + '</a>'
        + (!sameSource(p.source, source) ? ' <button type="button" class="btn btn-link btn-sm p-0 text-body-secondary js-related-source"'
          + ' data-kind="' + escape(source.kind) + '" data-id="' + escape(source.id) + '" data-label="' + escape(source.label) + '">'
          + 'Show ' + escape(source.label) + ' instead of this ' + (item.observation_id ? 'observation' : 'media file') + '</button>' : '')
        + '</span>'
      ).join('') + '</div>';
    }).join('');
  }

  function positionImage(p) {
    const viewer = query(p, '.comparison-viewer'), image = viewer.querySelector('img'), item = selected(p);
    viewer.classList.toggle('is-adjusted', !!image && (p.view === 'crop' || p.zoom !== 1));
    if (!image || !item || !image.naturalWidth || !image.naturalHeight) return;
    const width = viewer.clientWidth, height = viewer.clientHeight;
    const naturalWidth = image.naturalWidth, naturalHeight = image.naturalHeight;
    let scale = Math.min(width / naturalWidth, height / naturalHeight) * p.zoom;
    let x = (width - naturalWidth * scale) / 2 + p.panX;
    let y = (height - naturalHeight * scale) / 2 + p.panY;
    if (p.view === 'crop' && item.bbox) {
      const box = item.bbox;
      scale = Math.min(width / (naturalWidth * box[2] * 1.1), height / (naturalHeight * box[3] * 1.1)) * p.zoom;
      x = width / 2 - naturalWidth * scale * box[0] + p.panX;
      y = height / 2 - naturalHeight * scale * box[1] + p.panY;
    }
    image.style.width = naturalWidth + 'px';
    image.style.height = naturalHeight + 'px';
    image.style.transform = 'translate(' + x + 'px,' + y + 'px) scale(' + scale + ')';
    const overlay = viewer.querySelector('.comparison-bbox');
    if (overlay) {
      const box = item.bbox;
      Object.assign(overlay.style, {
        left: (x + naturalWidth * scale * (box[0] - box[2] / 2)) + 'px',
        top: (y + naturalHeight * scale * (box[1] - box[3] / 2)) + 'px',
        width: naturalWidth * scale * box[2] + 'px', height: naturalHeight * scale * box[3] + 'px'
      });
    }
  }

  function wireSearch(p) {
    const input = query(p, '.js-search'), results = query(p, '.comparison-search-results');
    const searchStatus = query(p, '.comparison-search-status');
    let timer, generation = 0, abort;
    function cancel() {
      clearTimeout(timer);
      generation++;
      abort?.abort();
      results.classList.add('d-none');
      searchStatus.textContent = '';
    }
    input.addEventListener('input', () => {
      cancel();
      const value = input.value.trim();
      if (!value) return;
      const current = generation;
      timer = setTimeout(async () => {
        abort = new AbortController();
        try {
          const response = await fetch(app.dataset.searchUrl + '?' + new URLSearchParams({
            kind: query(p, '.js-kind').value, q: value
          }), {signal: abort.signal, headers: {Accept: 'application/json'}});
          if (!response.ok) throw new Error('Search unavailable.');
          const data = await response.json();
          if (current !== generation) return;
          const matches = data.results || [];
          results.innerHTML = matches.map(source => '<button type="button" data-kind="' + escape(source.kind)
            + '" data-id="' + escape(source.id) + '">' + escape(source.label) + '</button>').join('')
            || '<div class="p-2 small">No matching sources.</div>';
          results.classList.remove('d-none');
          searchStatus.textContent = matches.length ? matches.length + ' matching sources. Press down arrow to browse.' : 'No matching sources.';
        } catch (error) {
          if (error.name === 'AbortError' || current !== generation) return;
          results.textContent = 'Search unavailable. Try again.';
          results.classList.remove('d-none');
        }
      }, 200);
    });
    results.addEventListener('click', event => {
      const button = event.target.closest('button[data-id]');
      if (!button) return;
      cancel();
      input.value = '';
      setSource(p, {kind: button.dataset.kind, id: button.dataset.id, label: button.textContent}, true);
      query(p, '.js-change-source').focus();
    });
    query(p, '.js-change-source').addEventListener('click', () => {
      cancel();
      input.value = '';
      p.changing = !p.changing;
      query(p, '.js-kind').value = p.source.kind;
      query(p, '.comparison-source-form').hidden = !p.changing;
      const change = query(p, '.js-change-source');
      change.textContent = p.changing ? 'Cancel' : 'Change';
      change.setAttribute('aria-expanded', String(p.changing));
      if (p.changing) input.focus();
    });
    query(p, '.js-kind').addEventListener('change', () => {
      cancel();
      input.value = '';
      input.focus();
    });
    query(p, '.js-clear-source').addEventListener('click', () => {
      cancel();
      input.value = '';
      setSource(p, null, true);
      input.focus();
    });
    input.addEventListener('keydown', event => {
      if (event.key === 'Escape') cancel();
      if (event.key !== 'ArrowDown' || results.classList.contains('d-none')) return;
      const first = results.querySelector('button');
      if (first) {
        event.preventDefault();
        first.focus();
      }
    });
    results.addEventListener('keydown', event => {
      if (event.key === 'Escape') {
        cancel();
        input.focus();
      } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        if (event.key === 'ArrowDown') event.target.nextElementSibling?.focus();
        else (event.target.previousElementSibling || input).focus();
      }
    });
    document.addEventListener('click', event => { if (!p.el.contains(event.target)) cancel(); });
  }

  function makePanel(slot) {
    const el = app.querySelector('[data-slot="' + slot + '"]');
    const p = {el, slot, source: null, mode: 'mediafiles', page: 1, itemId: null, items: [], data: null,
      generation: 0, error: '', loading: false};
    resetView(p);
    wireSearch(p);
    query(p, '.js-prev-item').addEventListener('click', () => moveItem(p, -1));
    query(p, '.js-next-item').addEventListener('click', () => moveItem(p, 1));
    query(p, '.comparison-related-sources').addEventListener('click', event => {
      const button = event.target.closest('.js-related-source');
      if (button) setSource(p, {kind: button.dataset.kind, id: button.dataset.id, label: button.dataset.label}, true);
    });
    query(p, '.js-mode').addEventListener('change', event => {
      if (!p.source) return;
      p.mode = event.target.value;
      p.page = 1;
      p.itemId = null;
      load(p);
    });
    query(p, '.comparison-gallery').addEventListener('click', event => {
      const button = event.target.closest('[data-item]');
      if (!button) return;
      const wasFocused = document.activeElement === button;
      chooseItem(p, button.dataset.item);
      if (wasFocused) query(p, '.comparison-thumb.is-selected')?.focus({preventScroll: true});
    });
    const viewer = query(p, '.comparison-viewer');
    viewer.addEventListener('wheel', event => {
      if (document.activeElement !== viewer || !viewer.querySelector('img')) return;
      event.preventDefault();
      zoomBoth(event.deltaY < 0 ? 1.12 : 1 / 1.12);
    }, {passive: false});
    viewer.addEventListener('pointerdown', event => {
      if (!viewer.querySelector('img')) return;
      viewer.focus();
      p.drag = {x: event.clientX, y: event.clientY};
      viewer.setPointerCapture(event.pointerId);
    });
    viewer.addEventListener('pointermove', event => {
      if (!p.drag) return;
      p.panX += event.clientX - p.drag.x;
      p.panY += event.clientY - p.drag.y;
      p.drag = {x: event.clientX, y: event.clientY};
      positionImage(p);
    });
    for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) viewer.addEventListener(event, () => {p.drag = null;});
    el.addEventListener('keydown', event => {
      if (event.target !== viewer && !event.target.matches('.comparison-thumb, .js-prev-item, .js-next-item')) return;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        moveItem(p, event.key === 'ArrowLeft' ? -1 : 1);
      }
    });
    if (window.ResizeObserver) new ResizeObserver(() => positionImage(p)).observe(viewer);
    else window.addEventListener('resize', () => positionImage(p));
    return p;
  }

  app.querySelector('.js-comparison-zoom-out')?.addEventListener('click', () => zoomBoth(.8));
  app.querySelector('.js-comparison-zoom-in')?.addEventListener('click', () => zoomBoth(1.25));
  app.querySelector('.js-comparison-crop')?.addEventListener('click', () => {
    sharedView = sharedView === 'crop' ? 'full' : 'crop';
    renderSharedView();
  });
  app.querySelector('.js-comparison-reset')?.addEventListener('click', () => {
    sharedView = 'full';
    sharedZoom = 1;
    renderSharedView();
  });

  app.querySelector('.js-comparison-clear').addEventListener('click', () => {
    for (const p of Object.values(panels)) {
      if (p.source) query(p, '.js-clear-source').click();
    }
    query(panels.a, '.js-search').focus();
  });

  // Capture both URL sources before either panel writes back its state.
  const params = new URLSearchParams(location.search);
  const tray = window.ComparisonTray?.getState() || {};
  for (const slot of ['a', 'b']) {
    const p = panels[slot] = makePanel(slot);
    const id = params.get(slot + '_id'), kind = params.get(slot + '_kind');
    if (id && kinds[kind]) {
      p.source = {kind, id, label: ''};
      p.mode = params.get(slot + '_mode') === 'observations' ? 'observations' : 'mediafiles';
      const page = Number(params.get(slot + '_page'));
      p.page = Number.isInteger(page) && page > 0 ? page : 1;
      p.itemId = params.get(slot + '_item');
      syncTray(p);
      load(p);
    } else if (tray[slot]) setSource(p, tray[slot]);
    else render(p);
  }
  document.addEventListener('comparison:change', event => {
    if (syncingTray) return;
    for (const slot of ['a', 'b']) {
      const incoming = event.detail?.[slot] || null;
      if (!sameSource(incoming, panels[slot].source)) setSource(panels[slot], incoming);
    }
  });
  const fullscreenToggle = app.querySelector('.js-comparison-fullscreen');
  document.addEventListener('fullscreenchange', () => {
    const active = document.fullscreenElement === app;
    fullscreenToggle.setAttribute('aria-pressed', String(active));
    fullscreenToggle.querySelector('span').textContent = active ? 'Exit full screen' : 'Full screen';
  });
  fullscreenToggle.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (app.requestFullscreen) await app.requestFullscreen();
    } catch (_) { /* Full-screen mode is optional in embedded browsers. */ }
  });
})();
