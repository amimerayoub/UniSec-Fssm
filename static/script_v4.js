/**
 * UniSec v4.0 — Full Frontend Logic
 * ──────────────────────────────────
 * • Tab navigation
 * • Detection polling (SSE)
 * • NFC scan flow
 * • Camera selector & switch
 * • Add Member (capture + train)
 * • Telegram settings
 * • Live recognition panel
 * • Alert/log panels
 */

// ─────────────────────────────────────────────
//  Audio
// ─────────────────────────────────────────────
let _audioCtx = null;
function _getCtx() { return (_audioCtx = _audioCtx || new (window.AudioContext || window.webkitAudioContext)()); }
function playTone(freq, dur, type = 'sine', gain = 0.28) {
  try {
    const ctx = _getCtx(), osc = ctx.createOscillator(), vol = ctx.createGain();
    osc.connect(vol); vol.connect(ctx.destination);
    osc.type = type; osc.frequency.setValueAtTime(freq, ctx.currentTime);
    vol.gain.setValueAtTime(gain, ctx.currentTime);
    vol.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);
    osc.start(ctx.currentTime); osc.stop(ctx.currentTime + dur);
  } catch (_) {}
}
function playGranted() { playTone(880, 0.15); setTimeout(() => playTone(1100, 0.2), 160); }
function playDenied()  { playTone(220, 0.2, 'sawtooth', 0.3); setTimeout(() => playTone(180, 0.3, 'sawtooth', 0.3), 220); }
function playDetect()  { playTone(620, 0.08, 'sine', 0.12); }

// ─────────────────────────────────────────────
//  Clock
// ─────────────────────────────────────────────
function updateClock() {
  const el = document.getElementById('header-clock');
  if (el) el.textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
}
updateClock();
setInterval(updateClock, 1000);

// ─────────────────────────────────────────────
//  Tab Navigation
// ─────────────────────────────────────────────
document.querySelectorAll('.nav-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => { c.classList.remove('active'); c.classList.add('hidden'); });
    tab.classList.add('active');
    const target = document.getElementById('tab-' + tab.dataset.tab);
    if (target) { target.classList.remove('hidden'); target.classList.add('active'); }
    if (tab.dataset.tab === 'cameras') loadCameraList();
    if (tab.dataset.tab === 'settings') loadTelegramStatus();
  });
});

// ─────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────
function fillUID(uid) {
  const el = document.getElementById('uid-input');
  if (el) { el.value = uid; el.focus(); }
}

// ─────────────────────────────────────────────
//  Detection Polling
// ─────────────────────────────────────────────
let _detPrev = null;
let _sseSource = null;

async function pollDetection() {
  try {
    const res  = await fetch('/detection_status');
    const data = await res.json();
    applyDetectionState(data.person_detected, data.camera_active, data.manual_mode);
  } catch (_) {
    setDetectionUI(false, false, true);
  }
}

function applyDetectionState(detected, active, manual) {
  if (detected && _detPrev === false && !manual) playDetect();
  _detPrev = detected;
  setDetectionUI(detected, active, manual);

  const hint = document.getElementById('locked-text');
  if (hint) hint.textContent = manual
    ? '⚠️ No camera — Manual Mode active'
    : '🎥 Stand in front of the camera to unlock NFC';

  const btn = document.getElementById('btn-scan');
  const lockedEl = document.getElementById('locked-hint');
  if (btn) btn.disabled = !detected;
  if (lockedEl) lockedEl.classList.toggle('hidden', detected);

  const nfcBadge = document.getElementById('nfc-badge');
  const nfcAnim  = document.getElementById('nfc-anim');
  if (detected) {
    if (nfcBadge) { nfcBadge.textContent = manual ? 'MANUAL' : 'READY'; nfcBadge.className = 'badge badge-active'; }
    if (nfcAnim)  nfcAnim.classList.add('active');
  } else {
    if (nfcBadge) { nfcBadge.textContent = 'IDLE'; nfcBadge.className = 'badge badge-idle'; }
    if (nfcAnim)  nfcAnim.classList.remove('active');
  }
}

function setDetectionUI(detected, active, manual) {
  const cls = detected ? 'person' : 'no-person';
  const opp = detected ? 'no-person' : 'person';

  const pill   = document.getElementById('detect-pill');
  const dot    = document.getElementById('detect-dot');
  const label  = document.getElementById('detect-label');
  const detBar = document.getElementById('det-bar');
  const detDot = document.getElementById('det-dot');
  const detTxt = document.getElementById('det-text');
  const feedBadge = document.getElementById('feed-badge');

  if (manual) {
    if (pill)   { pill.className = 'detect-pill'; pill.style.cssText = 'border-color:rgba(255,204,0,0.4);background:rgba(255,204,0,0.08);color:var(--yellow)'; }
    if (dot)    dot.style.cssText = 'background:var(--yellow)';
    if (label)  label.textContent = 'Manual Mode';
    if (detTxt) { detTxt.textContent = 'Manual Mode — camera offline'; detTxt.style.color = 'var(--yellow)'; }
    if (detBar) { detBar.classList.remove('person','no-person'); detBar.style.cssText = 'border-color:rgba(255,204,0,0.3)'; }
    if (feedBadge) { feedBadge.className = 'feed-badge'; feedBadge.textContent = '⚠️ Camera Unavailable'; }
  } else {
    if (pill)   { pill.style.cssText = ''; pill.className = `detect-pill ${cls}`; }
    if (dot)    { dot.style.cssText = ''; dot.className = `detect-dot ${cls}`; }
    if (label)  label.textContent = detected ? 'Person Detected' : 'No Person';
    if (detBar) { detBar.style.cssText = ''; detBar.className = `det-bar ${cls}`; }
    if (detDot) { detDot.className = `det-dot ${cls}`; }
    if (detTxt) { detTxt.textContent = detected ? 'Person in frame — NFC unlocked' : 'No person detected'; detTxt.style.color = detected ? 'var(--green)' : 'var(--red)'; }
    if (feedBadge) { feedBadge.className = `feed-badge ${cls}`; feedBadge.textContent = detected ? '✅ PERSON DETECTED' : '🚫 NO PERSON'; }
  }
}

// ─────────────────────────────────────────────
//  SSE live recognition
// ─────────────────────────────────────────────
let _recognizedPersons = [];
let _autofillUID = null;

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
  _sseSource.onerror = () => { _sseSource.close(); _sseSource = null; };
}

function renderRecognitionPanel(persons) {
  const list  = document.getElementById('recog-list');
  const count = document.getElementById('recog-count');
  if (!list) return;
  if (count) count.textContent = `${persons.length} person(s)`;
  if (!persons.length) { list.innerHTML = '<div class="empty-msg">No persons in frame</div>'; return; }
  list.innerHTML = '';
  persons.forEach(p => {
    const isKnown  = p.uid && p.name !== 'Unknown';
    const confPct  = Math.round((p.confidence || 0) * 100);
    const confCls  = confPct >= 75 ? 'high' : confPct >= 50 ? 'medium' : 'low';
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
      ${isKnown ? `<div class="recog-conf ${confCls}">${confPct}%</div>` : '<div class="recog-conf low">—</div>'}
    `;
    if (isKnown) { row.title = `Click to fill UID ${p.uid}`; row.addEventListener('click', () => fillUID(p.uid)); }
    list.appendChild(row);
  });
}

function updateAutofillHint(persons) {
  const hint   = document.getElementById('autofill-hint');
  const textEl = document.getElementById('autofill-text');
  if (!hint || !textEl) return;
  const identified = persons.filter(p => p.uid && p.name !== 'Unknown' && (p.confidence || 0) >= 0.6);
  if (!identified.length) { hint.classList.add('hidden'); _autofillUID = null; return; }
  const best = identified.reduce((a, b) => (a.confidence || 0) > (b.confidence || 0) ? a : b);
  _autofillUID = best.uid;
  textEl.textContent = `${best.name} recognized (${Math.round(best.confidence * 100)}%) — `;
  hint.classList.remove('hidden');
}

function applyAutofill() {
  if (_autofillUID) {
    fillUID(_autofillUID);
    const hint = document.getElementById('autofill-hint');
    if (hint) hint.classList.add('hidden');
  }
}
window.applyAutofill = applyAutofill;

// ─────────────────────────────────────────────
//  NFC Scan
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const btnScan  = document.getElementById('btn-scan');
  const uidInput = document.getElementById('uid-input');
  if (btnScan)  btnScan.addEventListener('click', () => { if (!uidInput.value.trim()) { uidInput.focus(); uidInput.style.borderColor = 'var(--red)'; setTimeout(() => { uidInput.style.borderColor = ''; }, 1500); return; } callScan(uidInput.value.trim()); });
  if (uidInput) uidInput.addEventListener('keydown', e => { if (e.key === 'Enter' && btnScan && !btnScan.disabled) btnScan.click(); });
});

async function callScan(uid) {
  const btnScan = document.getElementById('btn-scan');
  if (btnScan) btnScan.disabled = true;
  try {
    const res  = await fetch('/scan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ uid }) });
    const data = await res.json();
    handleScanResult(data);
    loadLogs();
  } catch (err) {
    addAlert('error', '❌ Server error — is Flask running?', 'denied');
  } finally {
    const res  = await fetch('/detection_status').catch(() => ({ json: () => ({}) }));
    const data = await res.json().catch(() => ({}));
    if (btnScan) btnScan.disabled = !data.person_detected;
  }
}

function handleScanResult(data) {
  const resultIdle    = document.getElementById('result-idle');
  const resultContent = document.getElementById('result-content');
  const resultTs      = document.getElementById('result-ts');
  const statusBanner  = document.getElementById('status-banner');
  const statusIcon    = document.getElementById('status-icon');
  const statusText    = document.getElementById('status-text');
  const studentInfo   = document.getElementById('student-info');
  const gallery       = document.getElementById('gallery');
  const deniedInfo    = document.getElementById('denied-info');
  const noDet         = document.getElementById('no-det');
  const resultCard    = document.getElementById('result-card');

  if (resultIdle) resultIdle.classList.add('hidden');
  if (resultContent) resultContent.classList.remove('hidden');
  if (resultTs) resultTs.textContent = data.timestamp || new Date().toLocaleTimeString();

  [studentInfo, gallery, deniedInfo, noDet].forEach(el => el && el.classList.add('hidden'));
  if (statusBanner) statusBanner.className = 'status-banner';

  if (data.status === 'granted') {
    if (statusBanner) statusBanner.classList.add('granted');
    if (statusIcon) statusIcon.textContent = '✅';
    if (statusText) statusText.textContent = 'Access Granted';

    document.getElementById('student-name').textContent = data.name;
    document.getElementById('student-uid').textContent  = `UID: ${data.uid}`;
    const meta = [data.major, data.year, data.role].filter(Boolean).join(' · ');
    document.getElementById('student-meta').textContent = meta;

    const avatar = document.getElementById('student-avatar');
    avatar.src = (data.images && data.images.length) ? data.images[0] : '/static/avatar_placeholder.png';
    avatar.onerror = () => { avatar.src = '/static/avatar_placeholder.png'; };

    if (studentInfo) studentInfo.classList.remove('hidden');

    // Gallery
    const grid  = document.getElementById('gallery-grid');
    const count = document.getElementById('gallery-count');
    if (grid) {
      grid.innerHTML = '';
      if (data.images && data.images.length) {
        data.images.forEach(src => {
          const img = document.createElement('img');
          img.src = src; img.alt = data.name; img.className = 'gallery-img'; img.loading = 'lazy';
          img.onclick = () => openLightbox(src);
          img.onerror = () => { img.style.display = 'none'; };
          grid.appendChild(img);
        });
        if (count) count.textContent = `${data.images.length} photo(s)`;
        if (gallery) gallery.classList.remove('hidden');
      }
    }

    // Method badge
    const badge = document.getElementById('method-badge');
    if (badge && data.recognition) {
      const r = data.recognition;
      const methodMap = {
        'face':      { cls: 'face',     label: '👤 Face recognized' },
        'reid':      { cls: 'reid',     label: '🕵️ ReID match' },
        'face+reid': { cls: 'combined', label: '✅ Face + ReID' },
        'nfc_only':  { cls: 'nfc_only', label: '💳 NFC only' },
      };
      const entry = methodMap[r.method] || { cls: 'nfc_only', label: `🔑 ${r.method}` };
      const conf  = r.face_confidence ? ` (${Math.round(r.face_confidence * 100)}%)` : '';
      badge.className   = `method-badge ${entry.cls}`;
      badge.textContent = entry.label + conf;
    }

    resultCard.classList.remove('flash-red', 'shake');
    void resultCard.offsetWidth;
    resultCard.classList.add('flash-green');
    setTimeout(() => resultCard.classList.remove('flash-green'), 1600);
    playGranted();
    addAlert('granted', `✅ ${data.name} — Access Granted`, 'granted');

  } else if (data.status === 'denied') {
    if (statusBanner) statusBanner.classList.add('denied');
    if (statusIcon) statusIcon.textContent = '🚫';
    if (statusText) statusText.textContent = data.message || 'Access Denied';
    document.getElementById('denied-uid').textContent = `UID: ${data.uid}` + (data.name ? ` — ${data.name}` : '');
    if (deniedInfo) deniedInfo.classList.remove('hidden');
    resultCard.classList.remove('flash-green'); void resultCard.offsetWidth;
    resultCard.classList.add('flash-red', 'shake');
    setTimeout(() => resultCard.classList.remove('flash-red','shake'), 1500);
    playDenied();
    addAlert('denied', `🚫 ${data.uid}: ${data.message}`, 'denied');

  } else if (data.status === 'blocked') {
    if (statusBanner) statusBanner.classList.add('denied');
    if (statusIcon) statusIcon.textContent = '🔒';
    if (statusText) statusText.textContent = 'Terminal Blocked';
    document.getElementById('no-det-msg').textContent = data.message || 'Too many failed attempts.';
    if (noDet) noDet.classList.remove('hidden');
    playDenied();
    addAlert('denied', '🔒 Terminal blocked', 'denied');

  } else if (data.status === 'outside_hours') {
    if (statusBanner) statusBanner.classList.add('no_detection');
    if (statusIcon) statusIcon.textContent = '🕐';
    if (statusText) statusText.textContent = 'Outside Allowed Hours';
    if (data.name) {
      document.getElementById('student-name').textContent = data.name;
      document.getElementById('student-uid').textContent  = `UID: ${data.uid}`;
      document.getElementById('student-meta').textContent = data.message;
      document.getElementById('student-avatar').src = '/static/avatar_placeholder.png';
      if (studentInfo) studentInfo.classList.remove('hidden');
    }
    playDenied();
    addAlert('denied', `🕐 ${data.name || data.uid}: ${data.message}`, 'no_detection');

  } else {
    if (statusBanner) statusBanner.classList.add('no_detection');
    if (statusIcon) statusIcon.textContent = '🎥';
    if (statusText) statusText.textContent = 'No Person Detected';
    document.getElementById('no-det-msg').textContent = data.message || 'Stand in front of the camera.';
    if (noDet) noDet.classList.remove('hidden');
  }
}

// ─────────────────────────────────────────────
//  Capabilities
// ─────────────────────────────────────────────
async function loadCapabilities() {
  const list = document.getElementById('caps-list');
  const trainStats = document.getElementById('train-stats');
  const settingsCaps = document.getElementById('settings-caps');
  try {
    const res  = await fetch('/api/v1/recognition/status');
    const data = await res.json();
    const rows = [
      { icon: '👤', name: 'Face Recognition',
        detail: `${data.face_recognition?.encodings_loaded ?? 0} encodings · ${data.face_recognition?.model ?? '—'} · tol ${data.face_recognition?.tolerance ?? '—'}`,
        on: data.face_recognition?.available },
      { icon: '🕵️', name: 'ReID Appearance',
        detail: `${data.reid?.references_indexed ?? 0} UIDs · ${data.reid?.backbone ?? '—'} · thr ${data.reid?.threshold ?? '—'}`,
        on: data.reid?.available },
      { icon: '🔄', name: 'DeepSORT Tracking',
        detail: `max_age ${data.deepsort?.max_age ?? '—'} frames`, on: data.deepsort?.available },
      ...(data.cameras || []).map(c => ({ icon: '📷', name: `Camera ${c.id}`, detail: `Thread: ${c.thread}`, on: c.healthy })),
    ];
    const html = rows.map(r => `
      <div class="cap-row ${r.on ? 'enabled' : 'disabled'}">
        <div class="cap-row-left">
          <span class="cap-row-icon">${r.icon}</span>
          <div><div class="cap-row-name">${r.name}</div><div class="cap-row-detail">${r.detail}</div></div>
        </div>
        <span class="cap-status ${r.on ? 'on' : 'off'}">${r.on ? 'ON' : 'OFF'}</span>
      </div>`).join('');
    if (list) list.innerHTML = html;
    if (trainStats) trainStats.innerHTML = html;
    if (settingsCaps) settingsCaps.innerHTML = html;
  } catch (_) {
    if (list) list.innerHTML = '<div class="empty-msg">Could not load capabilities</div>';
  }
}

// ─────────────────────────────────────────────
//  Alert panel
// ─────────────────────────────────────────────
function addAlert(type, message, cssClass) {
  ['alert-list', 'alert-list-full'].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    const noEl = el.querySelector('.empty-msg');
    if (noEl) noEl.remove();
    const time  = new Date().toLocaleTimeString('en-GB', { hour12: false });
    const icons = { granted: '✅', denied: '🚫', error: '❌' };
    const item  = document.createElement('div');
    item.className = `alert-item ${cssClass || type}`;
    item.innerHTML = `
      <span class="alert-icon">${icons[type] || '🔔'}</span>
      <div><div class="alert-title">${message}</div><div class="alert-time">${time}</div></div>`;
    el.insertBefore(item, el.firstChild);
    const all = el.querySelectorAll('.alert-item');
    if (all.length > 50) all[all.length - 1].remove();
  });
}

document.getElementById('clear-alerts')?.addEventListener('click', () => {
  const el = document.getElementById('alert-list');
  if (el) el.innerHTML = '<div class="empty-msg">No alerts yet</div>';
});
document.getElementById('clear-alerts-full')?.addEventListener('click', () => {
  const el = document.getElementById('alert-list-full');
  if (el) el.innerHTML = '<div class="empty-msg">No alerts yet</div>';
});

// ─────────────────────────────────────────────
//  Logs
// ─────────────────────────────────────────────
async function loadLogs() {
  try {
    const res  = await fetch('/logs');
    const data = await res.json();
    renderLogs(data.logs || []);
  } catch (_) {}
}

function renderLogs(logs) {
  const list = document.getElementById('log-list');
  if (!list) return;
  if (!logs.length) { list.innerHTML = '<div class="empty-msg">No log entries yet</div>'; return; }
  list.innerHTML = '';
  logs.forEach(entry => {
    const item  = document.createElement('div');
    item.className = `log-entry ${entry.status || ''}`;
    const label = entry.status === 'granted' ? entry.name
                : entry.status === 'denied'  ? `Unknown UID: ${entry.uid}`
                : `No person (${entry.detection || '—'})`;
    item.innerHTML = `
      <span class="log-dot"></span>
      <div><div class="log-name">${label}</div><div class="log-meta">${entry.timestamp}</div></div>`;
    list.appendChild(item);
  });
}

document.getElementById('refresh-logs')?.addEventListener('click', loadLogs);

// ─────────────────────────────────────────────
//  Students
// ─────────────────────────────────────────────
async function loadStudents() {
  try {
    const res  = await fetch('/students');
    const data = await res.json();
    renderStudents(data.students || []);
  } catch (_) {}
}

async function renderStudents(students) {
  const list = document.getElementById('students-list');
  if (!list) return;
  list.innerHTML = '';
  for (const s of students) {
    let avatar = '/static/avatar_placeholder.png';
    try {
      const r = await fetch(`/images/${s.uid}`);
      const d = await r.json();
      if (d.images && d.images.length) avatar = d.images[0];
    } catch (_) {}
    const row = document.createElement('div');
    row.className = 'student-row';
    row.innerHTML = `
      <img class="student-row-avatar" src="${avatar}" alt="${s.name}" onerror="this.src='/static/avatar_placeholder.png'"/>
      <div><div class="student-row-name">${s.name}</div><div class="student-row-uid">UID: ${s.uid}</div></div>`;
    row.addEventListener('click', () => { fillUID(s.uid); document.querySelector('.nav-tab[data-tab="main"]')?.click(); });
    list.appendChild(row);
  }
}

// ─────────────────────────────────────────────
//  Camera Management
// ─────────────────────────────────────────────
let _cameras = [];

async function loadCameraList() {
  try {
    const res  = await fetch('/api/v1/cameras');
    const data = await res.json();
    _cameras   = data.cameras || [];
    renderCameraList(_cameras, data.active);
    populateCamSelect(_cameras);
  } catch (_) {}
}

function renderCameraList(cameras, active) {
  const list = document.getElementById('camera-list');
  if (!list) return;
  if (!cameras.length) { list.innerHTML = '<div class="empty-msg">No cameras found</div>'; return; }
  list.innerHTML = '';
  cameras.forEach(cam => {
    const item = document.createElement('div');
    item.className = `camera-item ${cam.id === active ? 'active' : ''}`;
    item.innerHTML = `
      <div class="cam-info">
        <div class="cam-label">${cam.label}</div>
        <div class="cam-sub">${cam.type.toUpperCase()} · ID: ${cam.id}</div>
      </div>
      <button class="btn-sm btn-green" onclick="switchCamera('${cam.id}', '${cam.source}')">
        ${cam.id === active ? '✓ Active' : 'Switch'}
      </button>`;
    list.appendChild(item);
  });
}

function populateCamSelect(cameras) {
  const sel = document.getElementById('cam-select');
  if (!sel) return;
  sel.innerHTML = cameras.map(c => `<option value="${c.id}" data-source="${c.source}">${c.label}</option>`).join('');
}

async function switchCamera(camId, source) {
  try {
    const res  = await fetch('/api/v1/cameras/switch', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ camera_id: camId, source })
    });
    const data = await res.json();
    if (data.status === 'switched') {
      // Update the main live feed src to new camera
      const feed = document.getElementById('live-feed');
      if (feed) { feed.src = ''; setTimeout(() => { feed.src = `/video/${camId}`; }, 300); }
      addAlert('granted', `📷 Switched to Camera ${camId}`, 'no_detection');
      loadCameraList();
    }
  } catch (e) {
    addAlert('error', '❌ Camera switch failed', 'denied');
  }
}

document.getElementById('btn-switch-cam')?.addEventListener('click', () => {
  const sel = document.getElementById('cam-select');
  if (!sel || !sel.value) return;
  const opt = sel.options[sel.selectedIndex];
  const source = opt?.dataset?.source || sel.value;
  switchCamera(sel.value, source);
});

document.getElementById('btn-detect-cams')?.addEventListener('click', async () => {
  try {
    const res  = await fetch('/api/v1/cameras/detect', { method: 'POST' });
    const data = await res.json();
    _cameras = data.cameras || [];
    renderCameraList(_cameras, null);
    populateCamSelect(_cameras);
  } catch (_) {}
});

document.getElementById('btn-add-rtsp')?.addEventListener('click', async () => {
  const url   = document.getElementById('rtsp-url')?.value.trim();
  const label = document.getElementById('rtsp-label')?.value.trim();
  if (!url) return;
  try {
    const res  = await fetch('/api/v1/cameras/rtsp', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, label })
    });
    const data = await res.json();
    addAlert('granted', `📷 RTSP camera added: ${label || url}`, 'granted');
    loadCameraList();
  } catch (_) {}
});

// ─────────────────────────────────────────────
//  Add Member Flow
// ─────────────────────────────────────────────
let _capStream   = null;
let _capturing   = false;
let _capCount    = 0;
const CAP_TARGET = 15;

document.getElementById('btn-start-cap')?.addEventListener('click', async () => {
  const video  = document.getElementById('cap-video');
  const ph     = document.getElementById('cap-placeholder');
  const status = document.getElementById('cap-status');
  const btnCap = document.getElementById('btn-capture-frames');

  if (_capStream) {
    _capStream.getTracks().forEach(t => t.stop());
    _capStream = null;
    document.getElementById('btn-start-cap').innerHTML = '📷 Start Camera';
    if (ph) ph.style.display = '';
    if (video) video.style.display = 'none';
    if (btnCap) btnCap.disabled = true;
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    if (status) { status.textContent = 'Camera not supported in this browser.'; status.className = 'cap-status err'; }
    return;
  }

  try {
    _capStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false });
    video.srcObject = _capStream;
    await video.play();
    if (ph) ph.style.display = 'none';
    video.style.display = '';
    document.getElementById('btn-start-cap').innerHTML = '🚫 Stop Camera';
    if (btnCap) btnCap.disabled = false;
    if (status) { status.textContent = 'Camera ready. Enter UID and name, then start capture.'; status.className = 'cap-status ok'; }
  } catch (e) {
    if (status) { status.textContent = `Camera error: ${e.message}`; status.className = 'cap-status err'; }
  }
});

document.getElementById('btn-capture-frames')?.addEventListener('click', async () => {
  const uidEl   = document.getElementById('new-uid');
  const nameEl  = document.getElementById('new-name');
  const status  = document.getElementById('cap-status');
  const counter = document.getElementById('cap-counter');
  const countEl = document.getElementById('cap-count');
  const progWrap = document.getElementById('cap-progress-wrap');
  const progBar  = document.getElementById('cap-progress-bar');
  const progLbl  = document.getElementById('cap-progress-label');
  const regBtn   = document.getElementById('btn-register-member');
  const regSum   = document.getElementById('reg-summary');
  const sumCap   = document.getElementById('reg-captures');

  const uid  = uidEl?.value.trim();
  const name = nameEl?.value.trim();
  if (!uid || !name) {
    if (status) { status.textContent = 'Please enter UID and Name first.'; status.className = 'cap-status warn'; }
    return;
  }
  if (!_capStream) { return; }
  if (_capturing) return;

  _capturing = true;
  _capCount  = 0;

  const video  = document.getElementById('cap-video');
  const canvas = document.getElementById('cap-canvas');
  const ctx2d  = canvas.getContext('2d');

  if (counter) counter.style.display = '';
  if (progWrap) progWrap.classList.remove('hidden');

  document.getElementById('btn-capture-frames').disabled = true;
  document.getElementById('btn-capture-frames').innerHTML = '⏳ Capturing…';

  for (let i = 0; i < CAP_TARGET; i++) {
    await new Promise(r => setTimeout(r, 400));
    if (!_capturing) break;

    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;
    ctx2d.save(); ctx2d.scale(-1, 1); ctx2d.drawImage(video, -canvas.width, 0, canvas.width, canvas.height); ctx2d.restore();
    const b64 = canvas.toDataURL('image/jpeg', 0.85);

    try {
      const res  = await fetch('/api/v1/members/capture', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ uid, image: b64 })
      });
      const data = await res.json();
      if (data.status === 'saved') {
        _capCount++;
        if (countEl) countEl.textContent = _capCount;
        if (progBar) progBar.style.width = `${(_capCount / CAP_TARGET) * 100}%`;
        if (progLbl) progLbl.textContent = `${_capCount} / ${CAP_TARGET} frames`;
        if (status)  { status.textContent = `✅ Saved frame ${_capCount} — face detected`; status.className = 'cap-status ok'; }
      } else if (data.status === 'no_face') {
        if (status) { status.textContent = `⚠️ No face in frame — retrying…`; status.className = 'cap-status warn'; }
        i--; // retry this frame
      }
    } catch (_) {}
  }

  _capturing = false;
  document.getElementById('btn-capture-frames').disabled = false;
  document.getElementById('btn-capture-frames').innerHTML = '🔴 Start Capture';

  if (_capCount >= 5) {
    if (regBtn) regBtn.disabled = false;
    if (regSum) { regSum.classList.remove('hidden'); }
    if (sumCap) sumCap.textContent = `${_capCount} captures ready ✅`;
    if (status) { status.textContent = `✅ ${_capCount} images captured. Ready to register!`; status.className = 'cap-status ok'; }
  } else {
    if (status) { status.textContent = `Only ${_capCount} images saved (need at least 5). Try again.`; status.className = 'cap-status warn'; }
  }
});

document.getElementById('btn-register-member')?.addEventListener('click', async () => {
  const uid   = document.getElementById('new-uid')?.value.trim();
  const name  = document.getElementById('new-name')?.value.trim();
  const major = document.getElementById('new-major')?.value.trim() || 'N/A';
  const year  = document.getElementById('new-year')?.value.trim()  || 'N/A';
  const role  = document.getElementById('new-role')?.value || 'student';
  const result = document.getElementById('reg-result');

  if (!uid || !name) {
    if (result) { result.textContent = '❌ UID and Name are required.'; result.className = 'reg-result err'; result.classList.remove('hidden'); }
    return;
  }

  document.getElementById('btn-register-member').disabled = true;
  document.getElementById('btn-register-member').innerHTML = '⏳ Registering…';

  try {
    const res  = await fetch('/api/v1/members', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uid, name, major, year, role })
    });
    const data = await res.json();
    if (result) {
      if (data.status === 'created') {
        result.textContent = `✅ ${name} (${uid}) registered! ${data.captures} captures. Training started…`;
        result.className = 'reg-result ok';
        addAlert('granted', `✅ New member added: ${name}`, 'granted');
        loadStudents();
        setTimeout(loadCapabilities, 5000);
      } else {
        result.textContent = `❌ ${data.error || 'Registration failed.'}`;
        result.className = 'reg-result err';
      }
      result.classList.remove('hidden');
    }
  } catch (e) {
    if (result) { result.textContent = `❌ Server error: ${e.message}`; result.className = 'reg-result err'; result.classList.remove('hidden'); }
  } finally {
    document.getElementById('btn-register-member').disabled = false;
    document.getElementById('btn-register-member').innerHTML = '🧠 Register Member & Start Training';
  }
});

// ─────────────────────────────────────────────
//  Telegram settings
// ─────────────────────────────────────────────
async function loadTelegramStatus() {
  try {
    const res  = await fetch('/api/v1/telegram/status');
    const data = await res.json();
    const badge = document.getElementById('tg-status-badge');
    if (badge) {
      badge.textContent  = data.configured ? '✅ CONFIGURED' : 'NOT CONFIGURED';
      badge.className    = `badge ${data.configured ? 'badge-live' : 'badge-idle'}`;
    }
  } catch (_) {}
}

document.getElementById('btn-tg-save')?.addEventListener('click', async () => {
  const token  = document.getElementById('tg-token')?.value.trim();
  const chatId = document.getElementById('tg-chatid')?.value.trim();
  const result = document.getElementById('tg-result');
  if (!token || !chatId) {
    if (result) { result.textContent = '❌ Token and Chat ID are required.'; result.className = 'reg-result err'; result.classList.remove('hidden'); }
    return;
  }
  try {
    const res = await fetch('/api/v1/telegram/configure', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token, chat_id: chatId })
    });
    const data = await res.json();
    if (result) {
      result.textContent = data.status === 'configured' ? '✅ Telegram configured!' : '❌ Failed.';
      result.className = `reg-result ${data.status === 'configured' ? 'ok' : 'err'}`;
      result.classList.remove('hidden');
    }
    loadTelegramStatus();
  } catch (_) {}
});

document.getElementById('btn-tg-test')?.addEventListener('click', async () => {
  const result = document.getElementById('tg-result');
  if (result) { result.textContent = '⏳ Testing connection…'; result.className = 'reg-result'; result.classList.remove('hidden'); }
  try {
    const res  = await fetch('/api/v1/telegram/test', { method: 'POST' });
    const data = await res.json();
    if (result) {
      result.textContent = data.ok ? `✅ ${data.message}` : `❌ ${data.message}`;
      result.className   = `reg-result ${data.ok ? 'ok' : 'err'}`;
    }
  } catch (_) {
    if (result) { result.textContent = '❌ Network error.'; result.className = 'reg-result err'; }
  }
});

// Training buttons
document.getElementById('btn-retrain')?.addEventListener('click', async () => {
  const result = document.getElementById('train-result');
  if (result) { result.textContent = '⏳ Training started…'; result.className = 'reg-result'; result.classList.remove('hidden'); }
  try {
    const res = await fetch('/api/v1/train', { method: 'POST' });
    const data = await res.json();
    if (result) { result.textContent = '✅ Training started in background!'; result.className = 'reg-result ok'; }
    setTimeout(loadCapabilities, 8000);
  } catch (_) {}
});

document.getElementById('btn-reload-faces')?.addEventListener('click', async () => {
  const result = document.getElementById('train-result');
  try {
    const res  = await fetch('/api/v1/faces/reload', { method: 'POST' });
    const data = await res.json();
    if (result) { result.textContent = `✅ Faces reloaded: ${data.encodings} encodings.`; result.className = 'reg-result ok'; result.classList.remove('hidden'); }
    loadCapabilities();
  } catch (_) {}
});

// ─────────────────────────────────────────────
//  Lightbox
// ─────────────────────────────────────────────
function openLightbox(src) {
  const lb = document.getElementById('lightbox');
  const img = document.getElementById('lightbox-img');
  if (lb && img) { img.src = src; lb.classList.remove('hidden'); document.body.style.overflow = 'hidden'; }
}
function closeLightbox() {
  const lb = document.getElementById('lightbox');
  if (lb) { lb.classList.add('hidden'); document.body.style.overflow = ''; }
  const img = document.getElementById('lightbox-img');
  if (img) img.src = '';
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeLightbox(); });
window.openLightbox  = openLightbox;
window.closeLightbox = closeLightbox;

// ─────────────────────────────────────────────
//  Init
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadLogs();
  loadStudents();
  loadCapabilities();
  loadCameraList();
  startSSE();

  pollDetection();
  setInterval(pollDetection, 500);
  setInterval(loadLogs, 15000);
  setInterval(loadCapabilities, 30000);
});
