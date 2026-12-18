document.querySelectorAll('.camera-checks .check-thumbnail img').forEach(image => {
    const showFallback = () => {
        const fallbackSrc = image.dataset.fallbackSrc;
        if (fallbackSrc) {
            delete image.dataset.fallbackSrc;
            image.src = fallbackSrc;
        } else {
            image.hidden = true;
        }
    };
    image.addEventListener('error', showFallback);
    if (image.complete && !image.naturalWidth) showFallback();
});
document.querySelectorAll('.camera-checks [data-bs-toggle="tooltip"]').forEach(element => {
    bootstrap.Tooltip.getOrCreateInstance(element, { container: 'body' });
});
