// Wait for Bootstrap to release focus and unlock scrolling before moving to the checklist.
document.querySelector('[data-jump-to-checklist]')?.addEventListener('click', () => {
    document.getElementById('page-help').addEventListener('hidden.bs.offcanvas', () => {
        const checklist = document.getElementById('getting-started');
        checklist.focus({preventScroll: true});
        checklist.scrollIntoView({block: 'start'});
    }, {once: true});
});

// The server-rendered tables remain available when Plotly cannot load.
const dashboard = document.querySelector('.dashboard');
const root = document.documentElement;
const plots = [];

function plot(id, traces, layout) {
    const target = document.getElementById(id);
    const colors = getComputedStyle(dashboard);
    const gridcolor = colors.getPropertyValue('--rule');
    const config = {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ['select2d', 'lasso2d'],
    };
    Plotly.newPlot(target, traces, {
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        height: 260,
        font: {family: 'DM Sans, sans-serif', size: 12, color: colors.getPropertyValue('--muted')},
        margin: {t: 10, b: 35, l: 38, r: 12},
        xaxis: {gridcolor, zeroline: false, automargin: true, ...layout.xaxis},
        yaxis: {gridcolor, zeroline: false, automargin: true, ...layout.yaxis},
        barmode: 'stack',
        bargap: .36,
        legend: {orientation: 'h', x: 0, y: 1.15},
    }, config).then(() => {
        target.nextElementSibling.open = false;
        plots.push(target);
    });
}

function drawCharts() {
    const monthly = document.getElementById('monthly-data');
    const taxa = document.getElementById('taxa-data');
    const colors = getComputedStyle(dashboard);
    if (monthly) {
        const rows = JSON.parse(monthly.textContent);
        const monthIndex = month => Number(month.slice(0, 4)) * 12 + Number(month.slice(5));
        const monthSpan = monthIndex(rows.at(-1).month) - monthIndex(rows[0].month);
        const traces = ['image', 'video'].map(type => ({
            type: 'bar',
            name: type === 'image' ? 'Images' : 'Videos',
            x: rows.map(row => row.month),
            y: rows.map(row => row[type]),
            marker: {color: colors.getPropertyValue('--' + type + 's')},
            hovertemplate: '%{x|%B %Y} · %{y:,d}',
        }));
        plot('monthly-chart', traces, {
            xaxis: {
                type: 'date', tickformat: '%b\n%Y', showgrid: false,
                tick0: rows[0].month, dtick: 'M' + Math.ceil((monthSpan + 1) / 6),
            },
            yaxis: {rangemode: 'tozero', tickformat: ',d', dtick: rows.every(row => row.image + row.video < 6) ? 1 : undefined},
        });
    }
    if (taxa) {
        const rows = JSON.parse(taxa.textContent).reverse();
        plot('taxa-chart', [{
            type: 'bar', orientation: 'h',
            x: rows.map(row => row.count),
            y: rows.map(row => row.taxon__name.replaceAll('&', '&amp;').replaceAll('<', '&lt;')),
            marker: {color: colors.getPropertyValue('--images')},
            hovertemplate: '%{y} · %{x:,d} media files<extra></extra>',
        }], {
            xaxis: {rangemode: 'tozero', tickformat: ',d', dtick: rows.every(row => row.count < 6) ? 1 : undefined},
            yaxis: {type: 'category', showgrid: false},
        });
    }
}

if (window.Plotly) {
    drawCharts();
    new ResizeObserver(() => plots.forEach(chart => Plotly.Plots.resize(chart))).observe(document.getElementById('overview'));
    new MutationObserver(() => {
        const colors = getComputedStyle(dashboard);
        for (const chart of plots) {
            Plotly.relayout(chart, {
                'font.color': colors.getPropertyValue('--muted'),
                'xaxis.gridcolor': colors.getPropertyValue('--rule'),
                'yaxis.gridcolor': colors.getPropertyValue('--rule'),
            });
            Plotly.restyle(chart, {'marker.color': [colors.getPropertyValue('--images'), colors.getPropertyValue('--videos')]});
        }
    }).observe(root, {attributes: true, attributeFilter: ['data-bs-theme']});
}

const carousel = document.querySelector('[data-next-steps]');
const controls = carousel?.querySelector('[data-controls]');
if (controls) {
    const cards = [...carousel.querySelectorAll('[data-step]')];
    const pause = controls.querySelector('[data-pause]');
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let paused = motion.matches;
    let index = 0;
    function show(offset) {
        index = (index + offset + cards.length) % cards.length;
        cards.forEach((card, i) => { card.hidden = i !== index; });
        controls.querySelector('[data-position]').textContent = (index + 1) + ' / ' + cards.length;
        pause.textContent = paused ? 'Play' : 'Pause';
    }
    function navigate(offset) {
        paused = true;
        show(offset);
    }
    controls.querySelector('[data-prev]').addEventListener('click', () => navigate(-1));
    controls.querySelector('[data-next]').addEventListener('click', () => navigate(1));
    pause.addEventListener('click', () => { paused = !paused; show(0); });
    motion.addEventListener('change', () => { paused = motion.matches; show(0); });
    show(0);
    controls.hidden = false;
    window.setInterval(() => {
        if (!paused && !document.hidden && !carousel.matches(':hover, :focus-within')) show(1);
    }, 8000);
}
