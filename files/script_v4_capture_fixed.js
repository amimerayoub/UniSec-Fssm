/**
 * FSSM v4.1 — Capture Flow Fix (Frontend)
 * ─────────────────────────────────────────
 * Replaces the capture section of script_v4.js
 *
 * Changes:
 *  • Shows stability progress bar (0→5 frames)
 *  • Displays specific error messages from backend
 *  • Color-coded quality score feedback
 *  • Luminance warning when frame is too dark
 *  • Retry counter with clear guidance per failure type
 *  • "stabilizing" state handled gracefully
 *  • No longer counts failed frames as captures
 *  • Server-side capture button added (avoids sync issues)
 */

// ─────────────────────────────────────────────────────────
//  Constants
// ─────────────────────────────────────────────────────────
const CAP_TARGET          = 15;     // target number of good captures
const CAP_INTERVAL_MS     = 400;    // ms between capture attempts
const STABILITY_THRESHOLD = 5;      // must match backend (face_module.py)

// ─────────────────────────────────────────────────────────
//  State
// ─────────────────────────────────────────────────────────
let _capStream    = null;
let _capturing    = false;
let _capCount     = 0;     // successfully saved frames
let _attemptCount = 0;     // total frames sent (including failures)
let _stableCount  = 0;     // last known stable count from backend

// ─────────────────────────────────────────────────────────
//  UI helper — set capture status with color coding
// ─────────────────────────────────────────────────────────
function setCapStatus(msg, type = '') {
  const el = document.getElementById('cap-status');
  if (!el) return;
  el.textContent = msg;
  el.className   = `cap-status ${type}`;
}

// ─────────────────────────────────────────────────────────
//  UI helper — update stability bar
// ─────────────────────────────────────────────────────────
function updateStabilityBar(count, threshold = STABILITY_THRESHOLD) {
  const barEl  = document.getElementById('stability-bar');
  const lblEl  = document.getElementById('stability-label');
  if (!barEl)  return;

  const pct = Math.min(100, Math.round((count / threshold) * 100));
  barEl.style.width = `${pct}%`;

  // Color transition: red → yellow → green
  if (count >= threshold) {
    barEl.style.background = 'var(--green, #00ff88)';
    if (lblEl) lblEl.textContent = `✓ Stable (${count}/${threshold})`;
  } else if (count > 0) {
    barEl.style.background = 'var(--yellow, #ffcc00)';
    if (lblEl) lblEl.textContent = `Stabilizing ${count}/${threshold}…`;
  } else {
    barEl.style.background = 'var(--red, #ff3355)';
    if (lblEl) lblEl.textContent = `Hold still (0/${threshold})`;
  }
}

// ─────────────────────────────────────────────────────────
//  UI helper — update capture progress bar
// ─────────────────────────────────────────────────────────
function updateCaptureProgress(saved, target) {
  const bar  = document.getElementById('cap-progress-bar');
  const lbl  = document.getElementById('cap-progress-label');
  const cnt  = document.getElementById('cap-count');
  if (bar) bar.style.width = `${Math.round((saved / target) * 100)}%`;
  if (lbl) lbl.textContent = `${saved} / ${target} frames saved`;
  if (cnt) cnt.textContent  = saved;
}

// ─────────────────────────────────────────────────────────
//  UI helper — quality score badge
// ─────────────────────────────────────────────────────────
function renderQualityBadge(quality) {
  const el = document.getElementById('quality-badge');
  if (!el || !quality) return;

  const score = Math.round((quality.score || 0) * 100);
  let cls, label;

  if (!quality.ok) {
    cls   = 'quality-fail';
    label = `✗ ${quality.reason || 'Failed'}`;
  } else if (score >= 80) {
    cls   = 'quality-high';
    label = `★ ${score}% — Excellent`;
  } else if (score >= 60) {
    cls   = 'quality-mid';
    label = `◉ ${score}% — Good`;
  } else {
    cls   = 'quality-low';
    label = `○ ${score}% — Acceptable`;
  }

  el.className   = `quality-badge ${cls}`;
  el.textContent = label;
  el.classList.remove('hidden');
}

// ─────────────────────────────────────────────────────────
//  UI helper — luminance warning
// ─────────────────────────────────────────────────────────
function updateLumWarning(lum) {
  const el = document.getElementById('lum-warning');
  if (!el) return;
  if (lum < 50) {
    el.textContent = '⚠ Very dark — add lighting';
    el.className   = 'lum-warning critical';
    el.classList.remove('hidden');
  } else if (lum < 80) {
    el.textContent = '⚡ Low light — improve lighting for best results';
    el.className   = 'lum-warning warn';
    el.classList.remove('hidden');
  } else {
    el.classList.add('hidden');
  }
}

// ─────────────────────────────────────────────────────────
//  Camera start/stop (same as before)
// ─────────────────────────────────────────────────────────
document.getElementById('btn-start-cap')?.addEventListener('click', async () => {
  const video      = document.getElementById('cap-video');
  const ph         = document.getElementById('cap-placeholder');
  const btnCap     = document.getElementById('btn-capture-frames');
  const btnSrvCap  = document.getElementById('btn-server-capture');

  if (_capStream) {
    _capStream.getTracks().forEach(t => t.stop());
    _capStream = null;
    document.getElementById('btn-start-cap').innerHTML = '📷 Start Camera';
    if (ph)       ph.style.display = '';
    if (video)    video.style.display = 'none';
    if (btnCap)   btnCap.disabled = true;
    if (btnSrvCap) btnSrvCap.disabled = true;
    setCapStatus('Camera disabled.', '');
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    setCapStatus('Camera not supported in this browser.', 'err');
    return;
  }

  setCapStatus('Requesting camera permission…', 'info');

  try {
    _capStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = _capStream;
    await video.play();

    document.getElementById('cap-placeholder').style.display = 'none';
    video.style.display = '';
    document.getElementById('btn-start-cap').innerHTML = '🚫 Stop Camera';
    if (btnCap)   btnCap.disabled   = false;
    if (btnSrvCap) btnSrvCap.disabled = false;
    setCapStatus('Camera active — click "Start Capture" when ready.', 'ok');

  } catch (err) {
    _capStream = null;
    const msgs = {
      NotAllowedError:      'Permission denied. Allow camera access in browser settings.',
      PermissionDeniedError:'Permission denied. Allow camera access in browser settings.',
      NotFoundError:        'No camera found. Connect a webcam.',
      DevicesNotFoundError: 'No camera found. Connect a webcam.',
      NotReadableError:     'Camera in use by another app. Close it and retry.',
    };
    setCapStatus(msgs[err.name] || `Camera error: ${err.message}`, 'err');
  }
});

// ─────────────────────────────────────────────────────────
//  Main capture loop — FIXED
// ─────────────────────────────────────────────────────────
document.getElementById('btn-capture-frames')?.addEventListener('click', async () => {
  const uidEl   = document.getElementById('new-uid');
  const nameEl  = document.getElementById('new-name');

  const uid  = uidEl?.value.trim();
  const name = nameEl?.value.trim();

  if (!uid || !name) {
    setCapStatus('Enter UID and Name before capturing.', 'warn');
    return;
  }
  if (!_capStream) {
    setCapStatus('Start the camera first.', 'warn');
    return;
  }
  if (_capturing) return;

  _capturing    = true;
  _capCount     = 0;
  _attemptCount = 0;
  _stableCount  = 0;

  const video   = document.getElementById('cap-video');
  const canvas  = document.getElementById('cap-canvas');
  const ctx2d   = canvas.getContext('2d');
  const progWrap = document.getElementById('cap-progress-wrap');
  const regBtn   = document.getElementById('btn-register-member');
  const regSum   = document.getElementById('reg-summary');
  const sumCap   = document.getElementById('reg-captures');

  document.getElementById('btn-capture-frames').disabled = true;
  document.getElementById('btn-capture-frames').innerHTML = '⏳ Capturing…';

  if (progWrap) progWrap.classList.remove('hidden');

  // Show stability bar
  const stabWrap = document.getElementById('stability-wrap');
  if (stabWrap) stabWrap.classList.remove('hidden');

  setCapStatus('Starting capture — look at the camera…', 'info');

  // ── Capture loop ───────────────────────────────────────
  while (_capCount < CAP_TARGET && _capturing) {
    await new Promise(r => setTimeout(r, CAP_INTERVAL_MS));
    if (!_capturing) break;

    // Draw current video frame to canvas (mirrored to match display)
    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;
    ctx2d.save();
    ctx2d.scale(-1, 1);
    ctx2d.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
    ctx2d.restore();

    const b64 = canvas.toDataURL('image/jpeg', 0.88);
    _attemptCount++;

    let data;
    try {
      const res = await fetch('/api/v1/members/capture', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ uid, image: b64 }),
      });
      data = await res.json();
    } catch (netErr) {
      setCapStatus(`Network error: ${netErr.message}`, 'err');
      continue;
    }

    // ── Update stability bar ─────────────────────────────
    _stableCount = data.stable_count ?? _stableCount;
    updateStabilityBar(_stableCount, STABILITY_THRESHOLD);
    updateLumWarning(data.luminance ?? 100);
    renderQualityBadge(data.quality);

    // ── Handle each status from backend ──────────────────
    switch (data.status) {

      case 'saved':
        _capCount = data.total_captures;
        updateCaptureProgress(_capCount, CAP_TARGET);
        setCapStatus(data.message || `✅ Frame ${_capCount} saved`, 'ok');
        break;

      case 'stabilizing':
        // Face found but not yet stable — keep trying, no penalty
        setCapStatus(data.message || 'Hold still…', 'info');
        break;

      case 'no_face':
        // Provide specific guidance based on luminance
        if ((data.luminance ?? 100) < 50) {
          setCapStatus('⚠ Too dark — add more lighting', 'warn');
        } else if ((data.luminance ?? 100) < 80) {
          setCapStatus('⚡ Low light — look directly at the camera', 'warn');
        } else {
          setCapStatus(data.message || 'No face detected — look at camera', 'warn');
        }
        break;

      case 'low_quality':
        setCapStatus(data.message || 'Quality too low — try again', 'warn');
        break;

      case 'error':
        setCapStatus(`Error: ${data.message}`, 'err');
        break;

      default:
        setCapStatus(data.message || `Status: ${data.status}`, '');
    }
  }

  // ── Loop finished ─────────────────────────────────────
  _capturing = false;
  document.getElementById('btn-capture-frames').disabled = false;
  document.getElementById('btn-capture-frames').innerHTML = '🔴 Start Capture';

  if (_capCount >= 5) {
    if (regBtn)  regBtn.disabled = false;
    if (regSum)  regSum.classList.remove('hidden');
    if (sumCap)  sumCap.textContent = `${_capCount} / ${CAP_TARGET} captures ready ✅`;
    setCapStatus(
      `✅ Capture complete — ${_capCount} frames saved. Ready to register!`,
      'ok'
    );
  } else {
    setCapStatus(
      `Only ${_capCount} frames saved (need at least 5). Retry capture.`,
      'warn'
    );
  }
});

// ─────────────────────────────────────────────────────────
//  Server-side capture button (avoids browser sync issue)
// ─────────────────────────────────────────────────────────
document.getElementById('btn-server-capture')?.addEventListener('click', async () => {
  const uid  = document.getElementById('new-uid')?.value.trim();
  const name = document.getElementById('new-name')?.value.trim();

  if (!uid || !name) {
    setCapStatus('Enter UID and Name first.', 'warn');
    return;
  }

  const btn = document.getElementById('btn-server-capture');
  btn.disabled = true;
  btn.innerHTML = '⏳ Capturing from server…';
  setCapStatus('Requesting server-side capture…', 'info');

  try {
    const res  = await fetch('/api/v1/members/capture_server', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ uid }),
    });
    const data = await res.json();

    updateLumWarning(data.luminance ?? 100);
    renderQualityBadge(data.quality);

    if (data.status === 'saved') {
      _capCount = data.total_captures;
      updateCaptureProgress(_capCount, CAP_TARGET);
      setCapStatus(data.message || '✅ Server capture saved', 'ok');

      if (_capCount >= 5) {
        const regBtn = document.getElementById('btn-register-member');
        if (regBtn) regBtn.disabled = false;
      }
    } else {
      setCapStatus(data.message || `Failed: ${data.status}`, 'warn');
    }
  } catch (e) {
    setCapStatus(`Server error: ${e.message}`, 'err');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '🖥️ Capture from Server Camera';
  }
});

// ─────────────────────────────────────────────────────────
//  Stop capture
// ─────────────────────────────────────────────────────────
document.getElementById('btn-stop-capture')?.addEventListener('click', () => {
  _capturing = false;
  setCapStatus('Capture stopped.', '');
  const btn = document.getElementById('btn-capture-frames');
  if (btn) { btn.disabled = false; btn.innerHTML = '🔴 Start Capture'; }
});

// ─────────────────────────────────────────────────────────
//  CSS additions — inject into page head
//  (Alternatively add these to style_v4.css)
// ─────────────────────────────────────────────────────────
(function injectStyles() {
  const style = document.createElement('style');
  style.textContent = `
    /* ── Stability bar ── */
    .stability-wrap {
      margin-bottom: 10px;
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 6px;
      overflow: hidden;
    }
    .stability-track {
      height: 8px;
      background: rgba(0,0,0,0.3);
    }
    .stability-bar-fill {
      height: 100%;
      width: 0%;
      transition: width 0.3s ease, background 0.3s;
      border-radius: 4px;
    }
    .stability-label {
      font-family: var(--mono, monospace);
      font-size: 0.68rem;
      text-align: center;
      padding: 4px;
      color: var(--muted, #888);
    }

    /* ── Quality badge ── */
    .quality-badge {
      display: inline-block;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 3px 10px;
      border-radius: 6px;
      margin-bottom: 8px;
      font-family: var(--mono, monospace);
    }
    .quality-badge.quality-high { background: rgba(0,255,136,0.15); color: #00ff88; border: 1px solid rgba(0,255,136,0.3); }
    .quality-badge.quality-mid  { background: rgba(255,204,0,0.15); color: #ffcc00; border: 1px solid rgba(255,204,0,0.3); }
    .quality-badge.quality-low  { background: rgba(255,150,0,0.15); color: #ff9900; border: 1px solid rgba(255,150,0,0.3); }
    .quality-badge.quality-fail { background: rgba(255,51,85,0.15); color: #ff3355; border: 1px solid rgba(255,51,85,0.3); }

    /* ── Luminance warning ── */
    .lum-warning {
      font-size: 0.75rem;
      padding: 5px 10px;
      border-radius: 6px;
      margin-bottom: 8px;
      text-align: center;
    }
    .lum-warning.critical { background: rgba(255,40,40,0.12); color: #ff3355; border: 1px solid rgba(255,40,40,0.3); }
    .lum-warning.warn     { background: rgba(255,204,0,0.10); color: #ffcc00; border: 1px solid rgba(255,204,0,0.3); }

    /* ── Server capture btn ── */
    #btn-server-capture {
      background: linear-gradient(135deg, #1a3a5c, #0088cc);
      color: #fff;
      margin-top: 8px;
    }
  `;
  document.head.appendChild(style);
})();
