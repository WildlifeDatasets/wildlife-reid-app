(() => {
    function bindSelection() {
        const form = document.getElementById('duplicate-bulk-form');
        if (!form) return;
        const selectPage = document.getElementById('duplicate-select-page');
        const items = Array.from(document.querySelectorAll('.duplicate-select'));
        const count = document.getElementById('duplicate-selection-count');
        const preview = form.querySelector('[value="selected"]');
        if (!selectPage || !count || !preview) return;
        function updateSelection() {
            const selected = items.filter(item => item.checked).length;
            preview.disabled = selected === 0;
            selectPage.disabled = !items.length;
            selectPage.checked = selected > 0 && selected === items.length;
            selectPage.indeterminate = selected > 0 && selected < items.length;
            count.textContent = selected + ' selected';
        }
        selectPage.addEventListener('change', () => {
            for (const item of items) item.checked = selectPage.checked;
            updateSelection();
        });
        for (const item of items) item.addEventListener('change', updateSelection);
        updateSelection();
    }
    bindSelection();
    document.addEventListener('workspace:refreshed', bindSelection);
})();
