/**
 * overview.js — Overview dashboard page logic
 * Spec: Section 10.1 index.html
 */

'use strict';

let doughnutChart = null;
let clustersBarChart = null;
let trendLineChart = null;

// ── Entry point ──────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  setChartDefaults();
  populateBankDropdown('bankFilter');
  loadAll();
});

function getFilters() {
  return {
    bank:      document.getElementById('bankFilter').value || null,
    date_from: document.getElementById('dateFrom').value   || null,
    date_to:   document.getElementById('dateTo').value     || null,
  };
}

async function loadAll() {
  const f = getFilters();
  await Promise.all([
    loadSummary(f),
    loadClusters(),
    loadTrend(f),
  ]);
}

// ── Metric cards + doughnut ──────────────────────────────────────────────────
async function loadSummary(filters) {
  showSpinner('distSpinner');
  try {
    const data = await apiFetch('/sentiment/summary', filters);

    // Metric cards
    document.getElementById('mTotal').textContent = data.total.toLocaleString();
    document.getElementById('mNeg').textContent   = data.negative.toLocaleString();
    document.getElementById('mPos').textContent   = data.positive.toLocaleString();
    document.getElementById('mNegPct').textContent = `${data.pct_negative}% of reviews`;
    document.getElementById('mPosPct').textContent = `${data.pct_positive}% of reviews`;

    const subtitle = filters.bank ? filters.bank : 'All banks';
    document.getElementById('distSubtitle').textContent = subtitle;

    clearContainer('distSpinner');
    renderDoughnut(data);
  } catch (e) {
    showError('distSpinner', `Could not load summary: ${e.message}`);
  }
}

function renderDoughnut(data) {
  safeDestroyChart(doughnutChart);
  const ctx = document.getElementById('doughnutChart').getContext('2d');
  doughnutChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Negative', 'Positive', 'Neutral'],
      datasets: [{
        data: [data.negative, data.positive, data.neutral],
        backgroundColor: [COLOURS.negative, COLOURS.positive, COLOURS.neutral],
        borderColor: '#fff',
        borderWidth: 3,
        hoverOffset: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      cutout: '68%',
      plugins: {
        legend: { position: 'bottom' },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
              const pct = total ? ((ctx.parsed / total) * 100).toFixed(1) : 0;
              return ` ${ctx.label}: ${ctx.parsed.toLocaleString()} (${pct}%)`;
            },
          },
        },
      },
    },
  });
}

// ── Top 5 clusters bar ───────────────────────────────────────────────────────
async function loadClusters() {
  showSpinner('clustersSpinner');
  try {
    const data = await apiFetch('/clusters/', { min_size: 0 });
    const top5 = data.data.slice(0, 5);

    // Update cluster count metric
    document.getElementById('mClusters').textContent = data.total;

    clearContainer('clustersSpinner');
    renderClustersBar(top5);
  } catch (e) {
    showError('clustersSpinner', `Could not load clusters: ${e.message}`);
  }
}

function renderClustersBar(clusters) {
  safeDestroyChart(clustersBarChart);
  const ctx = document.getElementById('clustersBar').getContext('2d');

  const labels = clusters.map(c => truncateLabel(c.label, 22));
  const counts = clusters.map(c => c.review_count);

  clustersBarChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Reviews',
        data: counts,
        backgroundColor: COLOURS.negAlpha,
        borderColor: COLOURS.negative,
        borderWidth: 1.5,
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => clusters[items[0].dataIndex].label,
            label: (item) => ` ${item.parsed.x.toLocaleString()} reviews`,
          },
        },
      },
      scales: {
        x: { beginAtZero: true, ticks: { precision: 0 } },
        y: { ticks: { font: { size: 11 } } },
      },
      onClick: (_, elements) => {
        if (!elements.length) return;
        const cluster = clusters[elements[0].index];
        window.location.href = `drilldown.html?cluster_id=${cluster.cluster_id}&label=${encodeURIComponent(cluster.label)}`;
      },
    },
  });
}

// ── Weekly trend line ────────────────────────────────────────────────────────
async function loadTrend(filters) {
  showSpinner('trendSpinner');
  try {
    const data = await apiFetch('/sentiment/trend', filters);
    clearContainer('trendSpinner');
    renderTrendLine(data.data);
  } catch (e) {
    if (e.message.includes('404')) {
      clearContainer('trendSpinner', '<div class="om-empty">No date information available for trend chart.</div>');
    } else {
      showError('trendSpinner', `Could not load trend: ${e.message}`);
    }
  }
}

function renderTrendLine(points) {
  safeDestroyChart(trendLineChart);
  const ctx = document.getElementById('trendLine').getContext('2d');

  const labels   = points.map(p => formatWeek(p.week));
  const negData  = points.map(p => p.negative);
  const posData  = points.map(p => p.positive);
  const neuData  = points.map(p => p.neutral);

  trendLineChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Negative',
          data: negData,
          borderColor: COLOURS.negative,
          backgroundColor: COLOURS.negAlpha,
          tension: 0.35,
          fill: true,
          pointRadius: 3,
          pointHoverRadius: 5,
          borderWidth: 2,
        },
        {
          label: 'Positive',
          data: posData,
          borderColor: COLOURS.positive,
          backgroundColor: COLOURS.posAlpha,
          tension: 0.35,
          fill: true,
          pointRadius: 3,
          pointHoverRadius: 5,
          borderWidth: 2,
        },
        {
          label: 'Neutral',
          data: neuData,
          borderColor: COLOURS.neutral,
          backgroundColor: COLOURS.neuAlpha,
          tension: 0.35,
          fill: false,
          pointRadius: 2,
          pointHoverRadius: 4,
          borderWidth: 1.5,
          borderDash: [4, 3],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'bottom' } },
      scales: {
        x: { ticks: { maxTicksLimit: 12, font: { size: 11 } } },
        y: { beginAtZero: true, ticks: { precision: 0 } },
      },
    },
  });
}

// ── Helpers ──────────────────────────────────────────────────────────────────
function truncateLabel(str, max) {
  return str.length > max ? str.slice(0, max - 1) + '…' : str;
}
