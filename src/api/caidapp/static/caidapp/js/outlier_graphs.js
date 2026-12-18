const graphs = document.getElementById('outlier-graphs');

function updateOutlierGraphs() {
    if (!graphs.open || !window.Plotly) return;
    const colors = getComputedStyle(graphs);
    const surface = colors.getPropertyValue('--surface').trim();
    const ink = colors.getPropertyValue('--ink').trim();
    const rule = colors.getPropertyValue('--rule').trim();
    for (const graph of graphs.querySelectorAll('.plotly-graph-div')) {
        Plotly.relayout(graph, {
            paper_bgcolor: surface,
            plot_bgcolor: surface,
            'font.color': ink,
            'xaxis.gridcolor': rule,
            'yaxis.gridcolor': rule,
            'xaxis.zerolinecolor': rule,
            'yaxis.zerolinecolor': rule,
        }).then(() => Plotly.Plots.resize(graph));
    }
}

graphs.addEventListener('toggle', updateOutlierGraphs);
window.addEventListener('resize', updateOutlierGraphs);
new MutationObserver(updateOutlierGraphs).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-bs-theme'],
});
