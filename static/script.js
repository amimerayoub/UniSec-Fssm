/**
 * UniSec — Smart University Security System
 * Frontend Logic — upgraded for YOLOv8 real-time detection.
 *
 * Key change: no more manual "Detect" button.
 * We poll /detection_status every 500 ms and automatically
 * enable / disable the NFC Scan button based on YOLO output.
 */

// ─────────────────────────────────────────────
//  Audio — Web Audio API beeps
// ─────────────────────────────────────────────
let audioCtx = null;

function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}
function playTone(freq, dur, type = 'sine', gain = 0.28) {
  try {
    const ctx = getAudioCtx();
    const osc = ctx.createOscillator();
    const vol = ctx.createGain();
    osc.connect(vol); vol.connect(ctx.destination);
    osc.type = type;
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    vol.gain.setValueAtTime(gain, ctx.currentTime);
    vol.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);
    osc.start(ctx.currentTime); osc.stop(ctx.currentTime + dur);
  } catch (_) {}
}
function playGranted() { playTone(880,0.15); setTimeout(()=>playTone(1100,0.2),160); }
function playDenied()  { playTone(220,0.2,'sawtooth',0.3); setTimeout(()=>playTone(180,0.3,'sawtooth',0.3),220); }
function playDetect()  { playTone(620,0.08,'sine',0.12); }

// ─────────────────────────────────────────────
//  DOM References
// ─────────────────────────────────────────────
const btnScan          = document.getElementById('btn-scan');
const uidInput         = document.getElementById('uid-input');
const nfcBadge         = document.getElementById('nfc-badge');
const nfcAnim          = document.getElementById('nfc-animation');
const nfcLockedHint    = document.getElementById('nfc-locked-hint');
const camBadge         = document.getElementById('cam-badge');
const detectPill       = document.getElementById('detect-pill');
const detectDot        = document.getElementById('detect-dot');
const detectLabel      = document.getElementById('detect-label');
const detBar           = document.getElementById('detection-bar');
const detDot           = document.getElementById('det-dot');
const detText          = document.getElementById('det-text');
const feedBadge        = document.getElementById('feed-status-badge');
const resultCard       = document.getElementById('result-card');
const resultIdle       = document.getElementById('result-idle');
const resultContent    = document.getElementById('result-content');
const statusBanner     = document.getElementById('status-banner');
const statusIcon       = document.getElementById('status-icon');
const statusText       = document.getElementById('status-text');
const studentInfo      = document.getElementById('student-info');
const studentAvatar    = document.getElementById('student-avatar');
const studentName      = document.getElementById('student-name');
const studentUID       = document.getElementById('student-uid');
const studentMeta      = document.getElementById('student-meta');
const gallerySection   = document.getElementById('gallery-section');
const galleryGrid      = document.getElementById('gallery-grid');
const galleryCount     = document.getElementById('gallery-count');
const deniedInfo       = document.getElementById('denied-info');
const deniedUID        = document.getElementById('denied-uid');
const noDetectInfo     = document.getElementById('no-detect-info');
const noDetectMsg      = document.getElementById('no-detect-msg');
const resultTs         = document.getElementById('result-timestamp');
const alertList        = document.getElementById('alert-list');
const logList          = document.getElementById('log-list');
const studentsList     = document.getElementById('students-list');
const headerClock      = document.getElementById('header-clock');

// ─────────────────────────────────────────────
//  Live Clock
// ─────────────────────────────────────────────
function updateClock() {
  headerClock.textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
}
updateClock();
setInterval(updateClock, 1000);

// ─────────────────────────────────────────────
//  Quick-fill helper (called from HTML)
// ─────────────────────────────────────────────
function fillUID(uid) {
  uidInput.value = uid;
  uidInput.focus();
}

// ─────────────────────────────────────────────
//  Detection Status Polling  (every 500 ms)
// ─────────────────────────────────────────────
let lastDetected  = null;   // track transitions for sound
let detectionPrev = null;   // to detect rising edge (person just appeared)

async function pollDetection() {
  try {
    const res  = await fetch('/detection_status');
    const data = await res.json();
    applyDetectionState(data.person_detected, data.camera_active, data.manual_mode);
  } catch (_) {
    // Server not reachable — show error state
    setDetectionUI(false, false, false);
  }
}

function applyDetectionState(detected, cameraActive, manualMode) {
  // Play a soft beep on the rising edge (person just appeared)
  if (detected && detectionPrev === false && !manualMode) playDetect();
  detectionPrev = detected;

  setDetectionUI(detected, cameraActive, manualMode);

  // Update NFC locked hint text based on mode
  const hintEl = document.getElementById('nfc-locked-text');
  if (hintEl) {
    hintEl.textContent = manualMode
      ? '⚠️ No camera connected — Manual Mode active, NFC unlocking…'
      : '🎥 Stand in front of the camera to unlock NFC scan';
  }

  // Enable / disable NFC Scan button
  // In manual mode (no camera): always unlocked
  btnScan.disabled = !detected;
  nfcLockedHint.classList.toggle('hidden', detected);

  if (detected) {
    // Manual mode → amber badge; Camera mode → green badge
    nfcBadge.textContent = manualMode ? 'MANUAL' : 'READY';
    nfcBadge.className   = 'badge badge-active';
    nfcBadge.style.cssText = manualMode
      ? 'background:rgba(255,213,79,0.15);color:var(--yellow);border-color:rgba(255,213,79,0.4)'
      : '';
    nfcAnim.classList.add('active');
  } else {
    nfcBadge.textContent   = 'IDLE';
    nfcBadge.className     = 'badge badge-idle';
    nfcBadge.style.cssText = '';
    nfcAnim.classList.remove('active');
  }
}


function setDetectionUI(detected, cameraActive, manualMode) {
  const cls   = detected ? 'person' : 'no-person';
  const clsRm = detected ? 'no-person' : 'person';

  // ── Header pill ──────────────────────────────────────────
  if (manualMode) {
    // Yellow "Manual Mode" pill — camera offline, NFC still works
    detectPill.classList.remove('person', 'no-person');
    detectDot.classList.remove('person', 'no-person');
    detectPill.style.cssText = 'border-color:rgba(255,213,79,0.4);background:rgba(255,213,79,0.08);color:var(--yellow)';
    detectDot.style.cssText  = 'background:var(--yellow);box-shadow:0 0 6px var(--yellow)';
    detectLabel.textContent  = 'Manual Mode';
  } else {
    detectPill.style.cssText = '';
    detectDot.style.cssText  = '';
    detectPill.classList.remove(clsRm); detectPill.classList.add(cls);
    detectDot.classList.remove(clsRm);  detectDot.classList.add(cls);
    detectLabel.textContent  = detected ? 'Person Detected' : 'No Person';
  }

  // ── Detection bar (below video) ──────────────────────────
  if (manualMode) {
    detBar.classList.remove('person', 'no-person');
    detDot.classList.remove('person', 'no-person');
    detBar.style.cssText    = 'border-color:rgba(255,213,79,0.3);background:rgba(255,213,79,0.05)';
    detDot.style.cssText    = 'background:var(--yellow);box-shadow:0 0 6px var(--yellow)';
    detText.textContent     = 'Manual Mode — NFC unlocked (no camera connected)';
    detText.style.color     = 'var(--yellow)';
  } else {
    detBar.style.cssText = ''; detDot.style.cssText = '';
    detBar.classList.remove(clsRm); detBar.classList.add(cls);
    detDot.classList.remove(clsRm); detDot.classList.add(cls);
    detText.textContent  = !cameraActive ? 'Camera unavailable'
      : detected ? 'Person in frame — NFC unlocked' : 'No person detected';
    detText.style.color  = detected ? 'var(--green)' : 'var(--red)';
  }

  // ── Feed badge overlay on video ─────────────────────────
  feedBadge.classList.remove('person', 'no-person');
  if (manualMode) {
    feedBadge.style.cssText = 'background:rgba(255,213,79,0.2);color:var(--yellow);border-color:rgba(255,213,79,0.4)';
    feedBadge.textContent   = '⚠️ Camera Unavailable — Manual Mode';
  } else {
    feedBadge.style.cssText = '';
    feedBadge.classList.add(cls);
    feedBadge.textContent   = detected ? '✅ PERSON DETECTED' : '🚫 NO PERSON';
  }
}


// ─────────────────────────────────────────────
//  NFC Scan Button
// ─────────────────────────────────────────────
btnScan.addEventListener('click', () => {
  const uid = uidInput.value.trim();
  if (!uid) {
    uidInput.focus();
    uidInput.style.borderColor = 'var(--red)';
    setTimeout(() => { uidInput.style.borderColor = ''; }, 1500);
    return;
  }
  callScan(uid);
});

// Allow Enter key in UID field
uidInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !btnScan.disabled) btnScan.click();
});

// ─────────────────────────────────────────────
//  POST /scan
// ─────────────────────────────────────────────
async function callScan(uid) {
  btnScan.disabled = true;

  try {
    const res  = await fetch('/scan', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      // Backend now reads person_detected from the YOLO thread,
      // so we only need to send the UID.
      body: JSON.stringify({ uid }),
    });
    const data = await res.json();
    handleScanResult(data);
    loadLogs();
  } catch (err) {
    console.error('Scan error:', err);
    addAlert('error', '❌ Server error — is Flask running?', 'denied');
  } finally {
    // Re-enable based on current detection state
    const res  = await fetch('/detection_status').catch(() => ({ json: () => ({}) }));
    const data = await res.json().catch(() => ({}));
    btnScan.disabled = !(data.person_detected);
  }
}

// ─────────────────────────────────────────────
//  Handle Scan Response
// ─────────────────────────────────────────────
function handleScanResult(data) {
  resultIdle.classList.add('hidden');
  resultContent.classList.remove('hidden');
  resultTs.textContent = data.timestamp || new Date().toLocaleTimeString();

  // Hide sub-panels
  studentInfo.classList.add('hidden');
  gallerySection.classList.add('hidden');
  deniedInfo.classList.add('hidden');
  noDetectInfo.classList.add('hidden');
  statusBanner.className = 'status-banner';

  if (data.status === 'granted') {
    // ── GRANTED ─────────────────────────────────────────────
    statusBanner.classList.add('granted');
    statusIcon.textContent = '✅';
    statusText.textContent = 'Access Granted';

    studentName.textContent = data.name;
    studentUID.textContent  = `UID: ${data.uid}`;
    const meta = [data.major, data.year, data.role].filter(Boolean).join(' · ');
    studentMeta.textContent = meta;

    if (data.images && data.images.length > 0) {
      studentAvatar.src = data.images[0];
      studentAvatar.onerror = () => { studentAvatar.src = '/static/avatar_placeholder.png'; };
    } else {
      studentAvatar.src = '/static/avatar_placeholder.png';
    }
    studentInfo.classList.remove('hidden');

    // Gallery
    galleryGrid.innerHTML = '';
    if (data.images && data.images.length > 0) {
      data.images.forEach((src) => {
        const img = document.createElement('img');
        img.src       = src;
        img.alt       = data.name;
        img.className = 'gallery-img';
        img.loading   = 'lazy';
        img.onclick   = () => openLightbox(src);
        img.onerror   = () => { img.style.display = 'none'; };
        galleryGrid.appendChild(img);
      });
      galleryCount.textContent = `${data.images.length} photo${data.images.length > 1 ? 's' : ''}`;
      gallerySection.classList.remove('hidden');
    }

    resultCard.classList.remove('flash-red', 'shake');
    void resultCard.offsetWidth;
    resultCard.classList.add('flash-green');
    setTimeout(() => resultCard.classList.remove('flash-green'), 1600);
    playGranted();
    addAlert('granted', `✅ ${data.name} — Access Granted`, 'granted');

  } else if (data.status === 'denied') {
    // ── DENIED (unknown UID, revoked, suspended, expired) ────
    statusBanner.classList.add('denied');
    statusIcon.textContent = '🚫';
    statusText.textContent = data.message || 'Access Denied';

    deniedUID.textContent = `UID: ${data.uid}`;
    // Show name if available (revoked/suspended cards have a name)
    if (data.name) {
      deniedUID.textContent += ` — ${data.name}`;
    }
    deniedInfo.classList.remove('hidden');

    resultCard.classList.remove('flash-green');
    void resultCard.offsetWidth;
    resultCard.classList.add('flash-red', 'shake');
    setTimeout(() => resultCard.classList.remove('flash-red', 'shake'), 1500);
    playDenied();

    const alertMsg = data.name
      ? `🚫 ${data.name}: ${data.message}`
      : `🚫 UID ${data.uid}: ${data.message}`;
    addAlert('denied', alertMsg, 'denied');

  } else if (data.status === 'blocked') {
    // ── BLOCKED (brute-force protection) ──────────────────────
    statusBanner.classList.add('denied');
    statusIcon.textContent = '🔒';
    statusText.textContent = 'Terminal Blocked';
    noDetectMsg.textContent = data.message || 'Too many failed attempts.';
    noDetectInfo.classList.remove('hidden');

    resultCard.classList.remove('flash-green');
    void resultCard.offsetWidth;
    resultCard.classList.add('flash-red', 'shake');
    setTimeout(() => resultCard.classList.remove('flash-red', 'shake'), 1500);
    playDenied();
    addAlert('denied', `🔒 Terminal blocked — brute-force detected`, 'denied');

  } else if (data.status === 'outside_hours') {
    // ── OUTSIDE HOURS (schedule violation) ────────────────────
    statusBanner.classList.add('no_detection');
    statusIcon.textContent = '🕐';
    statusText.textContent = 'Outside Allowed Hours';

    // Show student info even though denied
    if (data.name) {
      studentName.textContent = data.name;
      studentUID.textContent  = `UID: ${data.uid}`;
      studentMeta.textContent = data.message || 'Access restricted by schedule';
      studentAvatar.src = '/static/avatar_placeholder.png';
      studentInfo.classList.remove('hidden');
    }

    resultCard.classList.remove('flash-green');
    void resultCard.offsetWidth;
    resultCard.classList.add('flash-red');
    setTimeout(() => resultCard.classList.remove('flash-red'), 1500);
    playDenied();
    addAlert('denied', `🕐 ${data.name || data.uid}: ${data.message}`, 'no_detection');

  } else {
    // ── NO DETECTION / OTHER ─────────────────────────────────
    statusBanner.classList.add('no_detection');
    statusIcon.textContent = '🎥';
    statusText.textContent = 'No Person Detected';
    noDetectMsg.textContent = data.message || 'Stand in front of the camera first.';
    noDetectInfo.classList.remove('hidden');
  }
}

// ─────────────────────────────────────────────
//  Alert Panel
// ─────────────────────────────────────────────
function addAlert(type, message, cssClass) {
  const noEl = alertList.querySelector('.no-alerts');
  if (noEl) noEl.remove();

  const time = new Date().toLocaleTimeString('en-GB', { hour12: false });
  const icons = { granted: '✅', denied: '🚫', error: '❌' };
  const item  = document.createElement('div');
  item.className = `alert-item ${cssClass || type}`;
  item.innerHTML = `
    <span class="alert-icon">${icons[type] || '🔔'}</span>
    <div class="alert-body">
      <div class="alert-title">${message}</div>
      <div class="alert-time">${time}</div>
    </div>`;
  alertList.insertBefore(item, alertList.firstChild);
  const all = alertList.querySelectorAll('.alert-item');
  if (all.length > 30) all[all.length - 1].remove();
}

document.getElementById('clear-alerts').addEventListener('click', () => {
  alertList.innerHTML = '<div class="no-alerts">No alerts yet</div>';
});

// ─────────────────────────────────────────────
//  Access Log
// ─────────────────────────────────────────────
async function loadLogs() {
  try {
    const res  = await fetch('/logs');
    const data = await res.json();
    renderLogs(data.logs || []);
  } catch (_) {
    logList.innerHTML = '<div class="log-loading">Could not load logs</div>';
  }
}

function renderLogs(logs) {
  if (logs.length === 0) {
    logList.innerHTML = '<div class="log-loading">No log entries yet</div>';
    return;
  }
  logList.innerHTML = '';
  logs.forEach((entry) => {
    const item  = document.createElement('div');
    item.className = `log-entry ${entry.status || ''}`;
    const label = entry.status === 'granted'      ? entry.name
                : entry.status === 'denied'       ? `Unknown UID: ${entry.uid}`
                : `No person (${entry.detection || '—'})`;
    item.innerHTML = `
      <span class="log-dot"></span>
      <div class="log-body">
        <div class="log-name">${label}</div>
        <div class="log-meta">${entry.timestamp}</div>
      </div>`;
    logList.appendChild(item);
  });
}

document.getElementById('refresh-logs').addEventListener('click', loadLogs);

// ─────────────────────────────────────────────
//  Students List
// ─────────────────────────────────────────────
async function loadStudents() {
  try {
    const res  = await fetch('/students');
    const data = await res.json();
    renderStudents(data.students || []);
  } catch (_) {
    studentsList.innerHTML = '<div class="log-loading">Could not load students</div>';
  }
}

async function renderStudents(students) {
  studentsList.innerHTML = '';
  for (const s of students) {
    let avatar = '/static/avatar_placeholder.png';
    try {
      const r = await fetch(`/images/${s.uid}`);
      const d = await r.json();
      if (d.images && d.images.length > 0) avatar = d.images[0];
    } catch (_) {}

    const row = document.createElement('div');
    row.className = 'student-row';
    row.title     = `Click to auto-fill UID ${s.uid}`;
    row.innerHTML = `
      <img class="student-row-avatar" src="${avatar}" alt="${s.name}"
           onerror="this.src='/static/avatar_placeholder.png'" />
      <div class="student-row-info">
        <div class="student-row-name">${s.name}</div>
        <div class="student-row-uid">UID: ${s.uid}</div>
      </div>`;
    row.addEventListener('click', () => {
      fillUID(s.uid);
      document.querySelector('.nfc-card').scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
    studentsList.appendChild(row);
  }
}

// ─────────────────────────────────────────────
//  Lightbox
// ─────────────────────────────────────────────
const lightbox    = document.getElementById('lightbox');
const lightboxImg = document.getElementById('lightbox-img');

function openLightbox(src) {
  lightboxImg.src = src;
  lightbox.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
}
function closeLightbox() {
  lightbox.classList.add('hidden');
  document.body.style.overflow = '';
  lightboxImg.src = '';
}
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeLightbox(); });

// ─────────────────────────────────────────────
//  Init
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadLogs();
  loadStudents();

  // Start polling YOLO detection state immediately, then every 500 ms
  pollDetection();
  setInterval(pollDetection, 500);

  // Refresh logs every 15 seconds
  setInterval(loadLogs, 15000);

  // Init browser camera module
  initBrowserCamera();
});


// ═══════════════════════════════════════════════════════════
//  BROWSER CAMERA MODULE
//  Uses navigator.mediaDevices.getUserMedia to access the
//  user's webcam directly from the browser (no server needed
//  for streaming).  On "Capture", the frame is drawn onto a
//  hidden <canvas>, exported as base64 JPEG, then POSTed to
//  Flask's /upload route which saves it to disk.
// ═══════════════════════════════════════════════════════════

function initBrowserCamera() {
  // ── DOM refs ────────────────────────────────────────────
  const video       = document.getElementById('bcam-video');
  const canvas      = document.getElementById('bcam-canvas');
  const ctx2d       = canvas.getContext('2d');
  const placeholder = document.getElementById('bcam-placeholder');
  const viewport    = document.getElementById('bcam-viewport');
  const statusEl    = document.getElementById('bcam-status');
  const badge       = document.getElementById('bcam-badge');
  const btnEnable   = document.getElementById('btn-enable-cam');
  const btnCapture  = document.getElementById('btn-capture');
  const previewWrap = document.getElementById('bcam-preview-wrap');
  const previewImg  = document.getElementById('bcam-preview-img');
  const previewTs   = document.getElementById('bcam-preview-ts');
  const downloadBtn = document.getElementById('bcam-download-btn');

  let stream = null;   // MediaStream instance (null when camera is off)

  // ── Helper: set status message ──────────────────────────
  function setStatus(msg, type = '') {
    statusEl.textContent  = msg;
    statusEl.className    = `bcam-status ${type}`;
  }

  // ── Enable Camera button ────────────────────────────────
  btnEnable.addEventListener('click', async () => {
    // If camera is already running → turn it off (toggle)
    if (stream) {
      stopCamera();
      return;
    }
    await startCamera();
  });

  // ── Start camera: request getUserMedia permission ────────
  async function startCamera() {
    // Check that the browser supports getUserMedia
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus('Camera not available in this browser.', 'error');
      return;
    }

    setStatus('Requesting camera permission…', 'info');
    btnEnable.disabled = true;

    try {
      // Ask for video only (no audio needed)
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });

      // Attach stream to <video> element and play
      video.srcObject = stream;
      await video.play();

      // Update UI to "ON" state
      placeholder.classList.add('hidden');
      viewport.classList.add('active');
      badge.textContent  = 'ON';
      badge.className    = 'badge badge-live';
      btnEnable.innerHTML  = '<span class="btn-icon">🚫</span> Disable Camera';
      btnCapture.disabled  = false;
      setStatus('Camera active — ready to capture.', 'success');

    } catch (err) {
      // Handle specific error types with clear messages
      stream = null;
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setStatus('Permission denied. Please allow camera access in your browser.', 'error');
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setStatus('No camera found. Please connect a webcam.', 'error');
      } else if (err.name === 'NotReadableError') {
        setStatus('Camera is in use by another app. Close it and try again.', 'error');
      } else {
        setStatus(`Camera error: ${err.message}`, 'error');
      }
    } finally {
      btnEnable.disabled = false;
    }
  }

  // ── Stop camera ──────────────────────────────────────────
  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    video.srcObject = null;
    placeholder.classList.remove('hidden');
    viewport.classList.remove('active');
    badge.textContent    = 'OFF';
    badge.className      = 'badge badge-idle';
    btnEnable.innerHTML  = '<span class="btn-icon">📷</span> Enable Camera';
    btnCapture.disabled  = true;
    setStatus('Camera disabled.', '');
  }

  // ── Capture Image button ─────────────────────────────────
  btnCapture.addEventListener('click', async () => {
    if (!stream || !video.videoWidth) {
      setStatus('No active video stream to capture.', 'error');
      return;
    }

    btnCapture.disabled = true;
    setStatus('Capturing…', 'info');

    // Flash animation on the viewport
    viewport.classList.add('flash');
    viewport.addEventListener('animationend', () => viewport.classList.remove('flash'), { once: true });

    // Draw current video frame onto hidden canvas
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;

    // Mirror the canvas to match the mirrored video display
    ctx2d.save();
    ctx2d.scale(-1, 1);
    ctx2d.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
    ctx2d.restore();

    // Export as base64 JPEG (quality 0.88)
    const base64 = canvas.toDataURL('image/jpeg', 0.88);

    // Upload to Flask /upload
    try {
      const res  = await fetch('/upload', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ image: base64 }),
      });
      const data = await res.json();

      if (data.status === 'success') {
        // Show preview of captured image
        previewImg.src        = data.url;
        previewTs.textContent = data.timestamp || new Date().toLocaleTimeString();
        downloadBtn.href      = data.url;
        downloadBtn.download  = data.filename || 'capture.jpg';
        previewWrap.classList.remove('hidden');

        setStatus(`Saved: ${data.filename}`, 'success');
        addAlert('capture', `📸 Browser capture saved`, 'no_detection');
      } else {
        setStatus(`Upload failed: ${data.error || 'Unknown error'}`, 'error');
      }
    } catch (err) {
      setStatus(`Upload error: ${err.message}`, 'error');
    } finally {
      btnCapture.disabled = false;
    }
  });

  // ── Clean up stream when page is closed ─────────────────
  window.addEventListener('beforeunload', () => {
    if (stream) stream.getTracks().forEach(t => t.stop());
  });
}
