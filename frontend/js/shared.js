/**
 * shared.js — utilities used by every dashboard page.
 * Loaded before page-specific JS files.
 */

// ── API base URL — change this if you deploy to a server ────────────────────
const BASE_URL = 'http://localhost:8000/api/v1';

// ── Spec colours — used by every chart ──────────────────────────────────────
const COLOURS = {
  negative: '#E24B4A',
  positive: '#1D9E75',
  neutral:  '#888780',
  negAlpha: 'rgba(226,75,74,.15)',
  posAlpha: 'rgba(29,158,117,.15)',
  neuAlpha: 'rgba(136,135,128,.15)',
  accent:   '#1F3864',
};

// ── Date formatter — DD Mon YYYY ─────────────────────────────────────────────
function formatDate(isoString) {
  if (!isoString) return '—';
  const d = new Date(isoString);
  if (isNaN(d)) return isoString;
  return d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
}

// ── Week string formatter e.g. "2024-03" → "Week 03 2024" ───────────────────
function formatWeek(weekStr) {
  if (!weekStr) return '';
  const parts = weekStr.split('-');
  return parts.length === 2 ? `Wk ${parts[1]} '${parts[0].slice(2)}` : weekStr;
}

// ── Fetch wrapper with spinner and error handling ────────────────────────────
async function apiFetch(endpoint, params = {}) {
  const url = new URL(BASE_URL + endpoint);
  Object.entries(params).forEach(([k, v]) => {
    if (v !== null && v !== undefined && v !== '') url.searchParams.set(k, v);
  });
  const res = await fetch(url.toString());
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ── Show / hide spinner ──────────────────────────────────────────────────────
function showSpinner(containerId) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = `
    <div class="om-spinner-wrap">
      <div class="om-spinner"></div>
      <span style="font-size:12px;color:var(--text-3)">Loading…</span>
    </div>`;
}

function showError(containerId, message) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = `
    <div class="om-error">
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"
           viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>
           <line x1="12" y1="16" x2="12.01" y2="16"/></svg>
      ${message}
    </div>`;
}

function clearContainer(containerId, html = '') {
  const el = document.getElementById(containerId);
  if (el) el.innerHTML = html;
}

// ── Star rating renderer ─────────────────────────────────────────────────────
function renderStars(rating) {
  if (!rating) return '<span style="color:var(--text-3)">—</span>';
  const filled = '★'.repeat(Math.min(rating, 5));
  const empty  = '☆'.repeat(Math.max(0, 5 - rating));
  return `<span class="om-stars">${filled}${empty}</span>`;
}

// ── Sentiment badge ──────────────────────────────────────────────────────────
function sentimentBadge(label) {
  const map = {
    negative: 'om-badge-neg',
    positive: 'om-badge-pos',
    neutral:  'om-badge-neu',
  };
  return `<span class="om-badge ${map[label] || ''}">${label}</span>`;
}

// ── Populate bank dropdown from API ─────────────────────────────────────────
async function populateBankDropdown(selectId, includeAll = true) {
  try {
    const data = await apiFetch('/banks/');
    const select = document.getElementById(selectId);
    if (!select) return;
    if (includeAll) select.innerHTML = '<option value="">All banks</option>';
    data.data.forEach(b => {
      const opt = document.createElement('option');
      opt.value = b.bank_name;
      opt.textContent = b.bank_name;
      select.appendChild(opt);
    });
  } catch (e) {
    console.warn('Could not load banks for dropdown:', e.message);
  }
}

// ── Chart.js default overrides ───────────────────────────────────────────────
// Called once per page after Chart.js loads
function setChartDefaults() {
  if (typeof Chart === 'undefined') return;
  Chart.defaults.font.family = "'DM Sans', system-ui, sans-serif";
  Chart.defaults.font.size   = 12;
  Chart.defaults.color       = '#4b5263';
  Chart.defaults.plugins.legend.labels.boxWidth  = 12;
  Chart.defaults.plugins.legend.labels.padding   = 16;
  Chart.defaults.plugins.tooltip.padding         = 10;
  Chart.defaults.plugins.tooltip.cornerRadius    = 6;
  Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(17,19,24,.85)';
  Chart.defaults.plugins.tooltip.titleFont       = { weight: '600', size: 12 };
  Chart.defaults.plugins.tooltip.bodyFont        = { size: 12 };
  Chart.defaults.scale.grid.color                = 'rgba(0,0,0,.05)';
  Chart.defaults.scale.border.display            = false;
}

// ── Destroy & redraw a chart safely ─────────────────────────────────────────
function safeDestroyChart(chartRef) {
  if (chartRef && typeof chartRef.destroy === 'function') chartRef.destroy();
}
