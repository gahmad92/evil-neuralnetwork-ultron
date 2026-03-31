const inputEl = document.getElementById('input');
const predictBtn = document.getElementById('predict');
const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');

const trainTextEl = document.getElementById('train-text');
const trainLabelEl = document.getElementById('train-label');
const addBtn = document.getElementById('add');
const addRetrainBtn = document.getElementById('add-retrain');
const retrainBtn = document.getElementById('retrain');
const trainOutputEl = document.getElementById('train-output');
const autoRetrainEl = document.getElementById('auto-retrain');
const refreshDatasetBtn = document.getElementById('refresh-dataset');
const datasetOutputEl = document.getElementById('dataset-output');
const logEl = document.getElementById('log-output');

function ultronLog(message) {
  if (!logEl) return;
  const time = new Date().toLocaleTimeString();
  logEl.textContent += `[${time}] ${message}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

let audioCtx = null;
function ensureAudio() {
  if (!audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    audioCtx = new Ctx();
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
  return audioCtx;
}

function playTone(freq, durationMs, type, gainValue) {
  const ctx = ensureAudio();
  if (!ctx) return;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type || 'sawtooth';
  osc.frequency.value = freq;
  gain.gain.value = gainValue || 0.04;
  osc.connect(gain);
  gain.connect(ctx.destination);
  const now = ctx.currentTime;
  gain.gain.setValueAtTime(gain.gain.value, now);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + (durationMs / 1000));
  osc.start(now);
  osc.stop(now + (durationMs / 1000));
}

function playUltronSound(type) {
  switch (type) {
    case 'analyze':
      playTone(380, 80, 'sawtooth', 0.05);
      setTimeout(() => playTone(520, 90, 'sawtooth', 0.045), 90);
      break;
    case 'inject':
      playTone(260, 70, 'square', 0.05);
      setTimeout(() => playTone(320, 70, 'square', 0.045), 80);
      break;
    case 'evolve':
      playTone(180, 120, 'triangle', 0.055);
      setTimeout(() => playTone(240, 120, 'triangle', 0.05), 140);
      setTimeout(() => playTone(300, 120, 'triangle', 0.045), 280);
      break;
    case 'complete':
      playTone(520, 90, 'sine', 0.05);
      setTimeout(() => playTone(780, 90, 'sine', 0.045), 90);
      break;
    case 'error':
      playTone(110, 180, 'sawtooth', 0.07);
      break;
    default:
      playTone(440, 80, 'sine', 0.04);
  }
}

predictBtn.addEventListener('click', async () => {
  const text = inputEl.value.trim();
  if (!text) return;
  ultronLog('Analyzing human input...');
  playUltronSound('analyze');
  statusEl.textContent = 'Predicting...';
  resultEl.textContent = '';
  try {
    const res = await fetch('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (data.error) {
      statusEl.textContent = '';
      resultEl.textContent = 'Error: ' + data.error;
      return;
    }
    statusEl.textContent = '';
    resultEl.innerHTML = `Prediction: <span class="label-${data.label}">${data.label.toUpperCase()}</span> (prob=${(data.prob||0).toFixed(3)})`;
    setTimeout(() => ultronLog('Decision computed.'), 800);
  } catch (e) {
    statusEl.textContent = '';
    resultEl.textContent = 'Network or server error';
    ultronLog('System error detected.');
    playUltronSound('error');
  }
});

async function postJSON(url, body) {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return res.json();
}

addBtn && addBtn.addEventListener('click', async () => {
  const text = trainTextEl.value.trim();
  if (!text) return;
  ultronLog('New logic injected into system.');
  playUltronSound('inject');
  const doRetrain = !!(autoRetrainEl && autoRetrainEl.checked);
  trainOutputEl.textContent = doRetrain ? 'Adding and retraining... (this may take a while)' : 'Adding...';
  const res = await postJSON('/api/add', { text, label: trainLabelEl.value, retrain: doRetrain });
  if (res.error) {
    trainOutputEl.textContent = 'Error: ' + res.error;
    ultronLog('Injection failed.');
    playUltronSound('error');
    return;
  }
  if (res.retrainStarted) {
    // poll status until retrain finishes
    pollRetrainStatus();
  } else {
    trainOutputEl.textContent = 'Added.';
  }
});

addRetrainBtn && addRetrainBtn.addEventListener('click', async () => {
  const text = trainTextEl.value.trim();
  if (!text) return;
  ultronLog('New logic injected into system.');
  playUltronSound('inject');
  trainOutputEl.textContent = 'Adding and retraining... (this may take a while)';
  const res = await postJSON('/api/add', { text, label: trainLabelEl.value, retrain: true });
  if (res.error) {
    trainOutputEl.textContent = 'Error: ' + res.error;
    ultronLog('Injection failed.');
    playUltronSound('error');
    return;
  }
  if (res.retrainStarted) pollRetrainStatus(); else trainOutputEl.textContent = 'Added.';
});

retrainBtn && retrainBtn.addEventListener('click', async () => {
  trainOutputEl.textContent = 'Retraining... (this may take a while)';
  ultronLog('Rebuilding internal model...');
  playUltronSound('evolve');
  const res = await postJSON('/api/retrain', {});
  if (res.error) { trainOutputEl.textContent = 'Error: ' + res.error; return; }
  if (res.retrainStarted) pollRetrainStatus(); else trainOutputEl.textContent = res.message || 'Retrain already in progress.';
});

async function pollRetrainStatus() {
  trainOutputEl.textContent = 'Retrain in progress...';
  const interval = 1000;
  const start = Date.now();
  const max = 1000 * 60 * 10; // 10 minutes max
  return new Promise((resolve) => {
    const id = setInterval(async () => {
      try {
        const r = await fetch('/api/status');
        const st = await r.json();
        if (!st.retrainInProgress) {
          clearInterval(id);
          trainOutputEl.textContent = 'Retrain completed.';
          alert('Retraining finished and model updated.');
          setTimeout(() => ultronLog('Evolution complete.'), 1200);
          playUltronSound('complete');
          resolve();
        } else {
          trainOutputEl.textContent = 'Retraining... (started ' + (st.lastStart ? new Date(st.lastStart).toLocaleTimeString() : '') + ')';
        }
      } catch (e) {
        clearInterval(id);
        trainOutputEl.textContent = 'Error checking retrain status';
        resolve();
      }
      if (Date.now() - start > max) {
        clearInterval(id);
        trainOutputEl.textContent = 'Retrain timeout.';
        resolve();
      }
    }, interval);
  });
}

async function refreshDataset() {
  try {
    const r = await fetch('/api/dataset');
    const j = await r.json();
    if (j.error) { datasetOutputEl.textContent = 'Error: ' + j.error; return; }
    datasetOutputEl.textContent = j.lines.join('\n');
  } catch (e) {
    datasetOutputEl.textContent = 'Failed to load dataset';
  }
}

refreshDatasetBtn && refreshDatasetBtn.addEventListener('click', refreshDataset);
// load once on startup
refreshDataset();
