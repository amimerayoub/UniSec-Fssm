/**
 * UniSec v3.0 — Frontend additions
 * ─────────────────────────────────
 * • SSE stream: /api/v1/live → live recognition panel
 * • Capabilities panel: /api/v1/recognition/status
 * • Auto-fill from recognized face
 * • Recognition method badge in result card
 *
 * Loaded AFTER script.js — extends, does not replace.
 */

// ─────────────────────────────────────────────
//  State
// ─────────────────────────────────────────────
let _recognizedPersons = [];   // [{track_id, uid, name, confidence, method}]
let _autofillUID       = null;
let _autofillName      = null;
let _sseSource         = null;

// ─────────────────────────────────────────────
//  SSE — Live recognition stream
// ─────────────────────────────────────────────
function startSSE() {
  if (_sseSource) _sseSource.close();

  _sseSource = new EventSource('/api/v1/live');

  _sseSource.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data);
      _recognizedPersons = data.persons || [];
      renderRecognitionPanel(_recognizedPersons);
      updateAutofillHint(_recognizedPersons);
    } catch (_) {}
  };

  _sseSource.onerror = () => {
    // SSE not available (older backend) — silent fallback
    _sseSource.close();
    _sseSource = null;
  };
}

// ─────────────────────────────────────────────
//  Render live recognition panel
// ─────────────────────────────────────────────
function renderRecognitionPanel(persons) {
  const list  = document.getElementById('recog-list');
  const count = document.getElementById('recog-count');
  if (!list || !count) return;

  count.textContent = `${persons.length} person(s)`;

  if (persons.length === 0) {
    list.innerHTML = '<div class="recog-empty">No persons in frame</div>';
    return;
  }

  list.innerHTML = '';
  persons.forEach((p) => {
    const isKnown  = p.uid && p.name !== 'Unknown';
    const confPct  = Math.round((p.confidence || 0) * 100);
    const confCls  = confPct >= 75 ? 'high' : confPct >= 50 ? 'medium' : 'low';
    const method   = (p.method || 'none').replace('+', '\\+');

    const row = document.createElement('div');
    row.className = 'recog-person';
    row.innerHTML = `
      <div class="recog-avatar">${isKnown ? '👤' : '❓'}</div>
      <div class="recog-info">
        <div class="recog-name ${isKnown ? '' : 'unknown'}">
          ${isKnown ? p.name : 'Unknown'}
          <span class="method-tag ${p.method || 'none'}">${(p.method || 'none').toUpperCase()}</span>
        </div>
        <div class="recog-meta">${p.uid ? `UID: ${p.uid}` : `Track #${p.track_id}`}</div>
      </div>
      ${isKnown
        ? `<div class="recog-conf ${confCls}">${confPct}%</div>`
        : '<div class="recog-conf low">—</div>'
      }
    `;
    // Click to fill UID
    if (isKnown) {
      row.style.cursor = 'pointer';
      row.title = `Click to fill UID ${p.uid}`;
      row.addEventListener('click', () => { fillUID(p.uid); });
    }
    list.appendChild(row);
  });
}

// ─────────────────────────────────────────────
//  Auto-fill hint
// ─────────────────────────────────────────────
function updateAutofillHint(persons) {
  const hint   = document.getElementById('autofill-hint');
  const textEl = document.getElementById('autofill-text');
  if (!hint || !textEl) return;

  const identified = persons.filter(p => p.uid && p.name !== 'Unknown'
                                         && (p.confidence || 0) >= 0.60);
  if (identified.length === 0) {
    hint.classList.add('hidden');
    _autofillUID  = null;
    _autofillName = null;
    return;
  }

  // Pick highest confidence
  const best = identified.reduce((a, b) =>
    (a.confidence || 0) > (b.confidence || 0) ? a : b
  );

  _autofillUID  = best.uid;
  _autofillName = best.name;

  textEl.textContent = `${best.name} recognized (${Math.round(best.confidence * 100)}%) — `;
  hint.classList.remove('hidden');
}

window.applyAutofill = function () {
  if (_autofillUID) {
    fillUID(_autofillUID);
    const hint = document.getElementById('autofill-hint');
    if (hint) hint.classList.add('hidden');
  }
};

// ─────────────────────────────────────────────
//  Capabilities panel
// ─────────────────────────────────────────────
async function loadCapabilities() {
  const list = document.getElementById('caps-list');
  if (!list) return;

  try {
    const res  = await fetch('/api/v1/recognition/status');
    const data = await res.json();
    renderCapabilities(data, list);
    updateHeaderPills(data);
  } catch (_) {
    list.innerHTML = '<div class="log-loading">Could not load capabilities</div>';
  }
}

function renderCapabilities(data, container) {
  const rows = [
    {
      icon: '👤',
      name: 'Face Recognition',
      detail: `${data.face_recognition?.encodings_loaded ?? 0} encodings · ${data.face_recognition?.model ?? '—'} · tol ${data.face_recognition?.tolerance ?? '—'}`,
      on: data.face_recognition?.available,
    },
    {
      icon: '🕵️',
      name: 'ReID Appearance',
      detail: `${data.reid?.references_indexed ?? 0} UIDs · ${data.reid?.backbone ?? '—'} · thr ${data.reid?.threshold ?? '—'}`,
      on: data.reid?.available,
    },
    {
      icon: '🔄',
      name: 'DeepSORT Tracking',
      detail: `max_age ${data.deepsort?.max_age ?? '—'} frames`,
      on: data.deepsort?.available,
    },
    ...((data.cameras || []).map((c, i) => ({
      icon: '📷',
      name: `Camera ${c.id}`,
      detail: `Thread: ${c.thread}`,
      on: c.healthy,
    }))),
  ];

  container.innerHTML = '';
  rows.forEach((r) => {
    const row = document.createElement('div');
    row.className = `cap-row ${r.on ? 'enabled' : 'disabled'}`;
    row.innerHTML = `
      <div class="cap-row-left">
        <span class="cap-row-icon">${r.icon}</span>
        <div>
          <div class="cap-row-name">${r.name}</div>
          <div class="cap-row-detail">${r.detail}</div>
        </div>
      </div>
      <span class="cap-row-status ${r.on ? 'on' : 'off'}">${r.on ? 'ON' : 'OFF'}</span>
    `;
    container.appendChild(row);
  });
}

function updateHeaderPills(data) {
  const capFace  = document.getElementById('cap-face');
  const capReid  = document.getElementById('cap-reid');
  const capTrack = document.getElementById('cap-track');

  if (capFace)  capFace.className  = `cap-pill ${data.face_recognition?.available ? 'active' : 'inactive'}`;
  if (capReid)  capReid.className  = `cap-pill ${data.reid?.available ? 'active' : 'inactive'}`;
  if (capTrack) capTrack.className = `cap-pill ${data.deepsort?.available ? 'active' : 'inactive'}`;
}

// ─────────────────────────────────────────────
//  Enrich result card with recognition method
// ─────────────────────────────────────────────
// Override handleScanResult to add v3 method badge
const _origHandleScanResult = window.handleScanResult;
if (typeof _origHandleScanResult === 'function') {
  window.handleScanResult = function (data) {
    _origHandleScanResult(data);

    const badge = document.getElementById('recog-method-badge');
    if (!badge) return;

    if (data.status !== 'granted' || !data.recognition) {
      badge.className = 'recog-method-badge hidden';
      return;
    }

    const r = data.recognition;
    const methodMap = {
      'face':       { cls: 'face',     label: '👤 Face recognized',     },
      'reid':       { cls: 'reid',     label: '🕵️ ReID appearance match', },
      'face+reid':  { cls: 'combined', label: '✅ Face + ReID confirmed',  },
      'nfc_only':   { cls: 'nfc_only', label: '💳 NFC card only',         },
    };

    const entry = methodMap[r.method] || { cls: 'nfc_only', label: `🔑 ${r.method}` };
    const confStr = r.face_confidence
      ? ` (${Math.round(r.face_confidence * 100)}% conf)`
      : '';

    badge.className   = `recog-method-badge ${entry.cls}`;
    badge.textContent = entry.label + confStr;
  };
}

// ─────────────────────────────────────────────
//  Init
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadCapabilities();
  startSSE();

  // Refresh capabilities every 30 s
  setInterval(loadCapabilities, 30_000);
});
