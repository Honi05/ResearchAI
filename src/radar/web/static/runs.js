// Runs page: stacked bar of per-step latency. Data comes from <script id="runs-chart-data">,
// which HTMX replaces every 20 s; colors come from CSS custom properties so dark mode follows.
(() => {
  "use strict";

  let chart = null;

  const cssVar = (name) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const fmtMs = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

  function render() {
    const dataEl = document.getElementById("runs-chart-data");
    const canvas = document.getElementById("runs-chart");
    if (chart) {
      chart.destroy();
      chart = null;
    }
    if (!dataEl || !canvas || typeof window.Chart === "undefined") return;

    const d = JSON.parse(dataEl.textContent);
    if (!d.run_ids.length) return;

    const series = Array.from({ length: 8 }, (_, i) => cssVar(`--series-${i + 1}`));
    const ink = cssVar("--ink-2");
    const rule = cssVar("--rule");
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.Chart.defaults.font.family = cssVar("--font-ui");

    chart = new window.Chart(canvas, {
      type: "bar",
      data: {
        labels: d.labels,
        datasets: d.datasets.map((ds, i) => ({
          label: ds.node.replaceAll("_", " "),
          data: ds.data,
          backgroundColor: series[i % series.length],
          borderWidth: 0,
          maxBarThickness: 28,
        })),
      },
      options: {
        animation: reduceMotion ? false : { duration: 250 },
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: {
            stacked: true,
            grid: { display: false },
            ticks: { color: ink, maxRotation: 0, autoSkip: true },
          },
          y: {
            stacked: true,
            border: { display: false },
            grid: { color: rule },
            ticks: { color: ink, callback: (v) => fmtMs(Number(v)) },
          },
        },
        plugins: {
          legend: { position: "bottom", labels: { color: ink, boxWidth: 10, boxHeight: 10 } },
          tooltip: {
            filter: (item) => item.parsed.y > 0,
            callbacks: {
              title: (items) => d.questions[items[0].dataIndex],
              label: (item) => `${item.dataset.label}: ${fmtMs(item.parsed.y)}`,
            },
          },
        },
      },
    });
  }

  document.addEventListener("DOMContentLoaded", render);
  document.addEventListener("htmx:afterSwap", (event) => {
    if (event.target && event.target.id === "runs-body") render();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
})();
