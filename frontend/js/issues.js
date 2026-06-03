/**
 * issues.js — Issue clusters page logic
 * Spec: Section 10.1 issues.html
 */

'use strict';

// Store all clusters for trend calculation
let _allClusters = [];

document.addEventListener('DOMContentLoaded', () => {
  setChartDefaults();
  populateBankDropdown('bankFilter');
  loadClusters();
});

function getFilters() {
  return {
    bank:     document.getElementById('bankFilter').value || null,
    min_size: parseInt(document.getElementById('minSize').value) || 0,
  };
}

async function loadClusters() {
  const f = getFilters();
  showSpinner('tableSpinner');
  document.getElementById('tableWrap').style.display = 'none';

  try {
    const data = await apiFetch('/clusters/', f);
    _allClusters = data.data;

    clearContainer('tableSpinner');
    document.getElementById('clusterCount').textContent =
      `${data.total} cluster${data.total !== 1 ? 's' : ''} found`;

    if (data.total === 0) {
      showError('tableSpinner', 'No clusters found. Try reducing the minimum cluster size.');
      return;
    }

    renderTable(data.data);
    document.getElementById('tableWrap').style.display = 'block';
  } catch (e) {
    showError('tableSpinner', `Could not load clusters: ${e.message}`);
  }
}

function renderTable(clusters) {
  const tbody = document.getElementById('clustersTbody');
  tbody.innerHTML = '';

  clusters.forEach((c, idx) => {
    // Trend indicator: compare first half vs second half of cluster as proxy
    // (real trend requires date data — show neutral arrow if unavailable)
    const trendHtml = trendArrow(idx, clusters.length);

    // Top 3 keywords as pills
    const kwPills = c.top_keywords.slice(0, 3)
      .map(k => `<span class="om-pill">${escHtml(k)}</span>`)
      .join('');

    const tr = document.createElement('tr');
    tr.className = 'clickable';
    tr.title = 'Click to view reviews in this cluster';
    tr.innerHTML = `
      <td style="color:var(--text-3);font-family:var(--mono)">${idx + 1}</td>
      <td style="font-weight:600;color:var(--text-1)">${escHtml(c.label)}</td>
      <td style="font-family:var(--mono);font-weight:600">${c.review_count.toLocaleString()}</td>
      <td>${kwPills}</td>
      <td>${trendHtml}</td>
    `;
    tr.addEventListener('click', () => {
      window.location.href = `drilldown.html?cluster_id=${c.cluster_id}&label=${encodeURIComponent(c.label)}`;
    });
    tbody.appendChild(tr);
  });
}

// ── Simple trend arrow: larger clusters near top = red, smaller = green ──────
// In a real system this compares weekly counts; here we use rank as a proxy.
function trendArrow(idx, total) {
  if (idx < total * 0.33)
    return `<span class="trend-up" title="High volume">↑ High</span>`;
  if (idx < total * 0.66)
    return `<span class="trend-flat" title="Medium volume">→ Mid</span>`;
  return `<span class="trend-down" title="Lower volume">↓ Low</span>`;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
