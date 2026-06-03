/**
 * compare.js — Bank comparison page logic
 * Spec: Section 10.1 compare.html
 */

'use strict';

let compareBarChart = null;

document.addEventListener('DOMContentLoaded', () => {
  setChartDefaults();
  loadComparison();
});

async function loadComparison() {
  showSpinner('barSpinner');
  showSpinner('tableSpinner');

  try {
    // Fetch sentiment by bank + all bank summaries in parallel
    const [byBank, banksData] = await Promise.all([
      apiFetch('/sentiment/by-bank'),
      apiFetch('/banks/'),
    ]);

    // Build top-cluster lookup: bank_name → label
    const topClusterMap = {};
    await Promise.all(
      banksData.data.map(async (b) => {
        try {
          const summary = await apiFetch(`/banks/${encodeURIComponent(b.bank_name)}/summary`);
          topClusterMap[b.bank_name] = summary.top_clusters.length
            ? summary.top_clusters[0].label
            : '—';
        } catch {
          topClusterMap[b.bank_name] = '—';
        }
      })
    );

    const banks = byBank.data;
    // Find bank with highest negative rate for highlighting
    const worstBank = banks.reduce((a, b) => b.pct_negative > a.pct_negative ? b : a, banks[0]);

    clearContainer('barSpinner');
    clearContainer('tableSpinner');

    renderBar(banks, worstBank);
    renderTable(banks, worstBank, topClusterMap);

    document.getElementById('worstBankNote').textContent =
      `Highest negative rate: ${worstBank.bank} (${worstBank.pct_negative}%) — highlighted in red`;
    document.getElementById('tableWrap').style.display = 'block';

  } catch (e) {
    showError('barSpinner', `Could not load comparison: ${e.message}`);
    showError('tableSpinner', '');
  }
}

// ── Grouped bar chart ────────────────────────────────────────────────────────
function renderBar(banks, worstBank) {
  safeDestroyChart(compareBarChart);
  const ctx = document.getElementById('compareBar').getContext('2d');

  const labels   = banks.map(b => b.bank);
  const negData  = banks.map(b => b.negative);
  const posData  = banks.map(b => b.positive);
  const neuData  = banks.map(b => b.neutral);

  // Highlight worst bank bar with a stronger red
  const negColors = banks.map(b =>
    b.bank === worstBank.bank ? COLOURS.negative : COLOURS.negAlpha
  );
  const negBorders = banks.map(b =>
    b.bank === worstBank.bank ? COLOURS.negative : COLOURS.negative
  );

  compareBarChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'Negative',
          data: negData,
          backgroundColor: negColors,
          borderColor: negBorders,
          borderWidth: 1.5,
          borderRadius: 3,
        },
        {
          label: 'Positive',
          data: posData,
          backgroundColor: COLOURS.posAlpha,
          borderColor: COLOURS.positive,
          borderWidth: 1.5,
          borderRadius: 3,
        },
        {
          label: 'Neutral',
          data: neuData,
          backgroundColor: COLOURS.neuAlpha,
          borderColor: COLOURS.neutral,
          borderWidth: 1.5,
          borderRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'bottom' } },
      scales: {
        x: { ticks: { font: { size: 11 } } },
        y: { beginAtZero: true, ticks: { precision: 0 } },
      },
    },
  });
}

// ── Summary table ─────────────────────────────────────────────────────────────
function renderTable(banks, worstBank, topClusterMap) {
  // Sort by pct_negative desc so worst bank is first
  const sorted = [...banks].sort((a, b) => b.pct_negative - a.pct_negative);
  const tbody = document.getElementById('compareTbody');
  tbody.innerHTML = '';

  sorted.forEach(b => {
    const isWorst = b.bank === worstBank.bank;
    const pctPos = b.total ? ((b.positive / b.total) * 100).toFixed(1) : '0.0';
    const pctNeu = b.total ? ((b.neutral  / b.total) * 100).toFixed(1) : '0.0';
    const topCluster = topClusterMap[b.bank] || '—';

    const tr = document.createElement('tr');
    if (isWorst) tr.classList.add('highlight-neg');
    tr.innerHTML = `
      <td style="font-weight:600">${escHtml(b.bank)}${isWorst ? ' <span title="Highest negative rate">⚠</span>' : ''}</td>
      <td style="font-family:var(--mono)">${b.total.toLocaleString()}</td>
      <td><span class="om-badge om-badge-neg">${b.pct_negative}%</span></td>
      <td><span class="om-badge om-badge-pos">${pctPos}%</span></td>
      <td><span class="om-badge om-badge-neu">${pctNeu}%</span></td>
      <td style="font-size:12px;color:var(--text-2)">${escHtml(topCluster)}</td>
    `;
    tbody.appendChild(tr);
  });
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
