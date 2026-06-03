/**
 * drilldown.js — Cluster detail / drill-down page logic
 * Spec: Section 10.1 drilldown.html
 *
 * Reads cluster_id + label from URL query params:
 *   drilldown.html?cluster_id=3&label=OTP+failures
 */

'use strict';

let trendChart = null;

document.addEventListener('DOMContentLoaded', () => {
  setChartDefaults();

  const params    = new URLSearchParams(window.location.search);
  const clusterId = params.get('cluster_id');
  const label     = params.get('label') || `Cluster ${clusterId}`;

  if (!clusterId) {
    showError('heroSpinner', 'No cluster selected. <a href="issues.html">Go back to clusters</a>.');
    return;
  }

  // Set page title
  document.title = `${label} — Opinion Mining Dashboard`;

  loadClusterDetail(clusterId, label);
  loadClusterTrend(clusterId);
});

// ── Cluster hero ─────────────────────────────────────────────────────────────
async function loadClusterDetail(clusterId, labelFallback) {
  showSpinner('heroSpinner');
  showSpinner('reviewsSpinner');

  try {
    const data = await apiFetch(`/clusters/${clusterId}/reviews`, { limit: 30 });

    clearContainer('heroSpinner');

    // Hero section
    document.getElementById('clusterLabel').textContent = data.label || labelFallback;

    // Keyword pills
    const pillsEl = document.getElementById('keywordPills');
    pillsEl.innerHTML = (data.top_keywords || [])
      .map(k => `<span class="om-pill neg">${escHtml(k)}</span>`)
      .join('');

    // Meta line
    document.getElementById('clusterMeta').textContent =
      `${data.review_count.toLocaleString()} reviews in this cluster`;

    document.getElementById('clusterHero').style.display = 'block';

    // Reviews table
    clearContainer('reviewsSpinner');
    renderReviews(data.reviews);
    document.getElementById('reviewsWrap').style.display = 'block';

  } catch (e) {
    showError('heroSpinner', `Could not load cluster: ${e.message}`);
    showError('reviewsSpinner', '');
  }
}

// ── Reviews table ─────────────────────────────────────────────────────────────
function renderReviews(reviews) {
  const tbody = document.getElementById('reviewsTbody');
  tbody.innerHTML = '';

  if (!reviews.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="om-empty">No reviews found.</td></tr>';
    return;
  }

  reviews.forEach(r => {
    const tr = document.createElement('tr');
    // Representative reviews get a subtle left border highlight
    if (r.is_representative) {
      tr.style.borderLeft = `3px solid var(--neg)`;
    }
    tr.innerHTML = `
      <td style="white-space:nowrap;font-weight:600">${escHtml(r.bank_name)}</td>
      <td style="white-space:nowrap;font-size:12px">${formatDate(r.review_date)}</td>
      <td>${renderStars(r.star_rating)}</td>
      <td>${sentimentBadge(r.sentiment_label)}</td>
      <td style="font-size:13px;line-height:1.5">${escHtml(r.raw_text)}</td>
    `;
    tbody.appendChild(tr);
  });
}

// ── Cluster trend line ────────────────────────────────────────────────────────
async function loadClusterTrend(clusterId) {
  showSpinner('trendSpinner');

  try {
    const data = await apiFetch('/clusters/trend', { cluster_id: clusterId });
    clearContainer('trendSpinner');
    renderTrend(data.data);
  } catch (e) {
    // Trend data requires review dates — graceful fallback if unavailable
    clearContainer('trendSpinner',
      '<div class="om-empty">Trend chart unavailable — reviews in this cluster have no date information.</div>'
    );
  }
}

function renderTrend(points) {
  safeDestroyChart(trendChart);

  if (!points.length) {
    clearContainer('trendSpinner', '<div class="om-empty">No trend data available.</div>');
    return;
  }

  const ctx = document.getElementById('clusterTrendLine').getContext('2d');

  trendChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: points.map(p => formatWeek(p.week)),
      datasets: [{
        label: 'Reviews in cluster',
        data: points.map(p => p.count),
        borderColor: COLOURS.negative,
        backgroundColor: COLOURS.negAlpha,
        fill: true,
        tension: 0.35,
        pointRadius: 4,
        pointHoverRadius: 6,
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { maxTicksLimit: 12, font: { size: 11 } } },
        y: { beginAtZero: true, ticks: { precision: 0 } },
      },
    },
  });
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
