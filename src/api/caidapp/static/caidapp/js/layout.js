document.addEventListener('DOMContentLoaded', function() {
    const sidebar = document.getElementById('sidebar');
    const sidebarToggle = document.getElementById('sidebarToggle');
    if (sidebar && sidebarToggle) {
        const mobileToggle = document.querySelector('[data-bs-target="#sidebar"]');
        const navbarTools = document.querySelector('.navbar-utilities');
        const drawerTools = sidebar.querySelector('.sidebar-utilities');
        const tools = Array.from(navbarTools.children);
        const phone = window.matchMedia('(max-width: 575.98px)');
        function placeTools() {
            const target = phone.matches ? drawerTools : navbarTools;
            target.append(...tools);
        }
        placeTools();
        phone.addEventListener('change', placeTools);

        sidebar.addEventListener('show.bs.offcanvas', () => mobileToggle.setAttribute('aria-expanded', 'true'));
        sidebar.addEventListener('shown.bs.offcanvas', () => {
            sidebar.querySelector('[aria-current]')?.scrollIntoView({block: 'nearest'});
        });
        sidebar.addEventListener('hidden.bs.offcanvas', () => mobileToggle.setAttribute('aria-expanded', 'false'));

        function setCollapsed(collapsed) {
            document.body.classList.toggle('sidebar-collapsed', collapsed);
            sidebarToggle.setAttribute('aria-expanded', String(!collapsed));
        }
        setCollapsed(localStorage.getItem('sidebar-collapsed') === 'true');
        sidebarToggle.addEventListener('click', () => {
            const collapsed = !document.body.classList.contains('sidebar-collapsed');
            setCollapsed(collapsed);
            localStorage.setItem('sidebar-collapsed', collapsed);
        });
    }

    // Server-side errors may be inside collapsed advanced settings.
    const invalid = document.querySelector('#appbody form [aria-invalid="true"]:not([disabled], [type="hidden"])');
    if (invalid) {
        for (let parent = invalid.parentElement; parent; parent = parent.parentElement) {
            if (parent.matches('details')) parent.open = true;
        }
        if (invalid.getClientRects().length) invalid.focus();
    } else {
        const error = document.querySelector('#appbody form [role="alert"] .errorlist.nonfield');
        if (error) {
            error.tabIndex = -1;
            error.focus();
        }
    }

    // Return focus to the control instead of leaving it in collapsed content.
    document.addEventListener('hide.bs.collapse', event => {
        if (!event.target.id || !event.target.contains(document.activeElement)) return;
        const id = CSS.escape(event.target.id);
        document.querySelector('[aria-controls="' + id + '"][data-bs-toggle="collapse"]')?.focus();
    });

    // Keep long action menus on the side with room, clear of the fixed navigation.
    document.addEventListener('show.bs.dropdown', event => {
        const toggle = event.target.closest('.browse-controls .dropdown-toggle');
        if (!toggle) return;
        const menu = toggle.parentElement.querySelector('.dropdown-menu');
        const rect = toggle.getBoundingClientRect();
        const header = document.querySelector('body > .navbar').getBoundingClientRect();
        const above = rect.top - header.bottom;
        const below = window.innerHeight - rect.bottom;
        toggle.parentElement.classList.toggle('dropup', above > below);
        menu.style.maxHeight = Math.max(0, Math.max(above, below) - 12) + 'px';
    });
    document.addEventListener('hidden.bs.dropdown', event => {
        const toggle = event.target.closest('.browse-controls .dropdown-toggle');
        if (toggle) toggle.parentElement.classList.remove('dropup');
    });

    // Highlight the current section.
    const currentPath = window.location.pathname;
    const menuLinks = document.querySelectorAll('#sidebar .nav-link, #sidebar .list-group-item');

    menuLinks.forEach(link => {
        // Keep the link name available when only its icon is visible.
        const label = link.querySelector('span')?.textContent.trim();
        if (label) {
            link.setAttribute('aria-label', label);
            link.title = label;
        }
        const exactMatch = link.getAttribute('href') === currentPath;
        if (exactMatch || link.dataset.currentSection === 'true') {
            link.classList.add('active');
            link.setAttribute('aria-current', exactMatch ? 'page' : 'location');
        }
    });

    // Keep bbox-bearing cards static until the user explicitly explores a video.
    // The animated WebP lives in a data attribute, so it is not downloaded up front.
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let activeMotionImage = null;

    function stopMotionPreview(image) {
        if (image !== activeMotionImage || !image?.dataset.staticSrc) {
            return;
        }
        image.src = image.dataset.staticSrc;
        image.closest('.bbox-preview-frame, .observation-preview')?.classList.remove('is-motion-playing');
        if (activeMotionImage === image) {
            activeMotionImage = null;
        }
    }

    document.querySelectorAll('.js-motion-preview[data-motion-src]').forEach(image => {
        const interactionTarget = image.closest('a') || image;
        image.dataset.staticSrc = image.currentSrc || image.src;

        const startMotionPreview = () => {
            if (reduceMotion.matches) {
                return;
            }
            if (activeMotionImage && activeMotionImage !== image) {
                stopMotionPreview(activeMotionImage);
            }
            image.src = image.dataset.motionSrc;
            image.closest('.bbox-preview-frame, .observation-preview')?.classList.add('is-motion-playing');
            activeMotionImage = image;
        };

        // Passing over a grid while scrolling should not fetch every animation.
        let hoverTimer;
        interactionTarget.addEventListener('pointerenter', event => {
            if (event.pointerType !== 'touch') hoverTimer = setTimeout(startMotionPreview, 180);
        });
        interactionTarget.addEventListener('pointerleave', () => {
            clearTimeout(hoverTimer);
            stopMotionPreview(image);
        });
        interactionTarget.addEventListener('focus', startMotionPreview);
        interactionTarget.addEventListener('blur', () => stopMotionPreview(image));
    });

    // Bounding boxes use coordinates relative to the original media file.  Card
    // previews use object-fit: contain, which can leave empty space around a
    // portrait or landscape image.  Keep the overlay's coordinate system on the
    // rendered image area rather than on the whole 4:3 preview frame.
    function syncContainedImageOverlay(frame) {
        const image = frame.querySelector('img');
        if (!image || !image.naturalWidth || !image.naturalHeight) {
            return;
        }

        const frameWidth = frame.clientWidth;
        const frameHeight = frame.clientHeight;
        if (!frameWidth || !frameHeight) {
            return;
        }

        const imageAspect = image.naturalWidth / image.naturalHeight;
        const frameAspect = frameWidth / frameHeight;
        const imageWidth = frameAspect > imageAspect ? frameHeight * imageAspect : frameWidth;
        const imageHeight = frameAspect > imageAspect ? frameHeight : frameWidth / imageAspect;
        frame.style.setProperty('--bbox-image-left', ((frameWidth - imageWidth) / 2) + 'px');
        frame.style.setProperty('--bbox-image-top', ((frameHeight - imageHeight) / 2) + 'px');
        frame.style.setProperty('--bbox-image-width', imageWidth + 'px');
        frame.style.setProperty('--bbox-image-height', imageHeight + 'px');
    }

    // Observations manage their own crop coordinates. Other browsers share one observer.
    const frames = document.querySelectorAll('.bbox-preview-frame');
    const observer = window.ResizeObserver && new ResizeObserver(entries => {
        entries.forEach(entry => syncContainedImageOverlay(entry.target));
    });
    frames.forEach(frame => {
        const image = frame.querySelector('img');
        if (!image) return;
        image.addEventListener('load', () => syncContainedImageOverlay(frame));
        observer?.observe(frame);
    });
    if (!observer && frames.length) {
        const sync = () => frames.forEach(syncContainedImageOverlay);
        sync();
        window.addEventListener('resize', sync);
        document.addEventListener('shown.bs.collapse', sync);
    }
});

// function toggleTheme() {
//     const html = document.documentElement;
//     html.dataset.bsTheme =
//         html.dataset.bsTheme === "dark" ? "light" : "dark";
// }
function toggleTheme() {
    const html = document.documentElement;
    const current = html.getAttribute('data-bs-theme') || 'light';
    const next = current === 'dark' ? 'light' : 'dark';

    html.setAttribute('data-bs-theme', next);
    localStorage.setItem('theme', next);
}

// Native POSTs navigate away. Keep the submitter enabled so its name/value reaches Django.
(() => {
    const pending = new Map();
    document.addEventListener('submit', event => {
        const form = event.target;
        if (pending.has(form)) {
            event.preventDefault();
            return;
        }
        const button = event.submitter || form.querySelector('button[type="submit"]');
        const message = button?.dataset.pending || form.dataset.pending;
        if (!message || !button || event.defaultPrevented) return;

        const status = document.createElement('span');
        status.className = 'request-feedback';
        status.setAttribute('role', 'status');
        button.after(status);
        button.setAttribute('aria-disabled', 'true');
        button.setAttribute('data-submitting', '');
        const delay = setTimeout(() => {
            const spinner = document.createElement('span');
            spinner.className = 'spinner-border spinner-border-sm';
            spinner.setAttribute('aria-hidden', 'true');
            status.append(spinner, message);
        }, 350);

        function reset() {
            clearTimeout(delay);
            clearTimeout(timeout);
            button.removeAttribute('aria-disabled');
            button.removeAttribute('data-submitting');
            status.remove();
            pending.delete(form);
        }
        // A stopped navigation may never fire pageshow. Allow recovery without resending.
        const timeout = setTimeout(() => {
            reset();
            status.textContent = 'No confirmation yet. Check whether the change took effect before trying again.';
            button.after(status);
            form.addEventListener('submit', () => status.remove(), {once: true});
        }, 60000);
        pending.set(form, reset);
    });
    window.addEventListener('pageshow', () => pending.forEach(reset => reset()));
})();
