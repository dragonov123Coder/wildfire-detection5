// Phone capture page: self-registers this device as an rgb_only unit (once,
// persisted in localStorage so reloading doesn't create a new unit every
// time), then streams camera frames to the server as periodic JPEG POSTs.
(function () {
  const STORAGE_KEY = 'wildfire_phone_unit_id';
  const CAPTURE_INTERVAL_MS = 500; // 2 FPS target -- actual rate caps at however fast upload+inference round-trips
  const JPEG_QUALITY = 0.8;

  const statusEl = document.getElementById('status-text');
  const dashLink = document.getElementById('dash-link');
  const video = document.getElementById('preview');
  const canvas = document.createElement('canvas');

  let unitId = localStorage.getItem(STORAGE_KEY);
  let latestGps = null;
  let uploadInFlight = false;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', !!isError);
  }

  async function registerUnit() {
    const resp = await fetch('/api/units/register_phone', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!resp.ok) throw new Error('Registration failed (' + resp.status + ')');
    const unit = await resp.json();
    localStorage.setItem(STORAGE_KEY, unit.unit_id);
    return unit.unit_id;
  }

  function startGeolocation() {
    if (!('geolocation' in navigator)) return;
    navigator.geolocation.watchPosition(
      (pos) => { latestGps = { lat: pos.coords.latitude, lon: pos.coords.longitude }; },
      () => { /* denied or unavailable -- frames still upload without GPS */ },
      { enableHighAccuracy: false, maximumAge: 10000 }
    );
  }

  async function requestWakeLock() {
    try {
      if ('wakeLock' in navigator) await navigator.wakeLock.request('screen');
    } catch (e) {
      // Best-effort; capture still works, the screen just might sleep.
    }
  }

  async function startCamera() {
    // navigator.mediaDevices is only exposed on a secure context (https://,
    // localhost, or an origin explicitly allowlisted via chrome://flags/
    // #unsafely-treat-insecure-origin-as-secure). If it's missing entirely,
    // the browser never even reached a permission prompt -- that's a
    // different problem than the user denying access, so say so plainly
    // instead of letting a raw "undefined" TypeError surface.
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        `Camera API unavailable on this origin (${window.location.origin}). ` +
        'This page needs to be treated as a secure context: on Android Chrome, set ' +
        'chrome://flags/#unsafely-treat-insecure-origin-as-secure to this exact origin ' +
        '(scheme + host + port, no trailing slash) and tap Relaunch -- not just reload.'
      );
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment' },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  }

  async function reRegisterAfterNotFound() {
    // The cached unit_id no longer exists server-side (deleted via the Unit
    // Manager, or the DB was reset) -- without this, every future frame
    // POST 404s forever with no way to recover since main() only registers
    // when localStorage is empty.
    localStorage.removeItem(STORAGE_KEY);
    unitId = await registerUnit();
    dashLink.href = `/units/${encodeURIComponent(unitId)}`;
  }

  function captureAndUploadFrame() {
    if (uploadInFlight || !video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      uploadInFlight = true;
      const form = new FormData();
      form.append('frame', blob, 'frame.jpg');
      if (latestGps) {
        form.append('lat', latestGps.lat);
        form.append('lon', latestGps.lon);
      }
      fetch(`/api/units/${encodeURIComponent(unitId)}/frame`, { method: 'POST', body: form })
        .then((r) => {
          if (r.status === 404) return reRegisterAfterNotFound();
          if (!r.ok) throw new Error('upload failed');
          setStatus(`Streaming as ${unitId}`);
        })
        .catch(() => setStatus(`Streaming as ${unitId} (last upload failed, retrying…)`, true))
        .finally(() => { uploadInFlight = false; });
    }, 'image/jpeg', JPEG_QUALITY);
  }

  async function main() {
    try {
      if (!unitId) {
        setStatus('Registering device…');
        unitId = await registerUnit();
      }
      dashLink.href = `/units/${encodeURIComponent(unitId)}`;
      dashLink.hidden = false;

      setStatus('Requesting camera access…');
      await startCamera();

      startGeolocation();
      requestWakeLock();

      setStatus(`Streaming as ${unitId}`);
      setInterval(captureAndUploadFrame, CAPTURE_INTERVAL_MS);
    } catch (e) {
      setStatus('Error: ' + e.message, true);
    }
  }

  main();
})();
