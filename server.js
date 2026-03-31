const http = require('http');
const fs = require('fs');
const path = require('path');
const { exec } = require('child_process');
const NeuralNetwork = require('./src/net');
const loader = require('./src/text_loader');
const modelIO = require('./src/model_io');

const MODEL_PATH = path.join(__dirname, 'models', 'interrogation_model.json');
const META_PATH = path.join(__dirname, 'models', 'interrogation_meta.json');
const DATA_PATH = path.join(__dirname, 'data', 'interrogation_yesno.txt');
let nn = null;
let vocab = null;
let retrainInProgress = false;
const ONLINE_ETA = 0.6;
const ONLINE_STEPS = 5;

function loadModel() {
  if (!fs.existsSync(MODEL_PATH) || !fs.existsSync(META_PATH)) {
    console.error('Model or metadata missing. Run the trainer first.');
    return false;
  }
  nn = modelIO.loadModel(MODEL_PATH, NeuralNetwork);
  const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8'));
  vocab = new Map(meta.vocab);
  return true;
}

function triggerRetrain(callback) {
  if (retrainInProgress) {
    return callback && callback(new Error('Retrain already in progress'));
  }
  retrainInProgress = true;
  // record start time
  triggerRetrain.lastStart = Date.now();
  const cmd = 'node train_interrogation.js';
  const proc = exec(cmd, { cwd: __dirname, maxBuffer: 1024 * 1024 * 10 }, (err, stdout, stderr) => {
    retrainInProgress = false;
    triggerRetrain.lastEnd = Date.now();
    triggerRetrain.lastError = err ? (err.message || String(err)) : null;
    // attempt to reload model regardless
    try { loadModel(); } catch (e) { /* ignore */ }
    if (err) return callback(err, { stdout, stderr });
    return callback(null, { stdout, stderr });
  });
  // stream output to console
  proc.stdout && proc.stdout.pipe(process.stdout);
  proc.stderr && proc.stderr.pipe(process.stderr);
}

function onlineUpdate(text, label) {
  if (!nn || !vocab) return false;
  const x = loader.textToVector(text, vocab);
  const y = loader.labelToArray(label);
  for (let i = 0; i < ONLINE_STEPS; i++) {
    nn.updateMiniBatch([[x, y]], ONLINE_ETA);
  }
  // persist updated weights
  modelIO.saveModel(MODEL_PATH, nn);
  return true;
}

const mime = (p) => {
  if (p.endsWith('.html')) return 'text/html';
  if (p.endsWith('.js')) return 'application/javascript';
  if (p.endsWith('.css')) return 'text/css';
  return 'text/plain';
};

const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  let pathname = url.pathname;
  if (pathname.length > 1 && pathname.endsWith('/')) pathname = pathname.slice(0, -1);

  // return dataset contents
  if (req.method === 'GET' && pathname === '/api/dataset') {
    try {
      const raw = fs.readFileSync(DATA_PATH, 'utf8');
      const lines = raw.split(/\r?\n/).filter(Boolean);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ lines }));
    } catch (e) {
      res.writeHead(500, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: e.message }));
    }
    return;
  }

  if (req.method === 'POST' && pathname === '/api/predict') {
    let body = '';
    req.on('data', chunk => body += chunk.toString());
    req.on('end', () => {
      try {
        const { text } = JSON.parse(body);
        if (!nn || !vocab) {
          res.writeHead(500, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'Model not loaded. Run trainer first.' }));
          return;
        }
        const vec = loader.textToVector(text, vocab);
        const out = nn.feedforward(vec)[0];
        const label = out >= 0.5 ? 'yes' : 'no';
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ label, prob: out }));
      } catch (e) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Bad request' }));
      }
    });
    return;
  }

  // Add new training example and optionally retrain
  if (req.method === 'POST' && pathname === '/api/add') {
    let body = '';
    req.on('data', c => body += c.toString());
    req.on('end', () => {
      try {
        const { text, label, retrain } = JSON.parse(body);
        if (!text || !label) throw new Error('Missing text or label');
        const line = `${text.replace(/\r?\n/g,' ')}\t${label}\n`;
        fs.appendFileSync(DATA_PATH, line, 'utf8');
        // quick online learning so the new example can be tested immediately
        if (!nn || !vocab) {
          try { loadModel(); } catch (e) { /* ignore */ }
        }
        const onlineTrained = onlineUpdate(text, label);
        if (retrain) {
          // start retrain in background and respond immediately
          triggerRetrain(() => {});
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: true, retrainStarted: true, onlineTrained }));
        } else {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: true, retrainStarted: false, onlineTrained }));
        }
      } catch (e) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: e.message }));
      }
    });
    return;
  }

  // trigger retrain only
  if (req.method === 'POST' && pathname === '/api/retrain') {
    // start retrain in background and respond immediately
    if (retrainInProgress) {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, retrainStarted: false, message: 'Retrain already in progress' }));
      return;
    }
    triggerRetrain(() => {});
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, retrainStarted: true }));
    return;
  }

  if (req.method === 'GET' && pathname === '/api/status') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ retrainInProgress, lastStart: triggerRetrain.lastStart || null, lastEnd: triggerRetrain.lastEnd || null, lastError: triggerRetrain.lastError || null }));
    return;
  }

  if (req.method === 'GET') {
    let filePath = null;
    if (pathname === '/' || pathname === '/index.html') filePath = path.join(__dirname, 'public', 'index.html');
    else filePath = path.join(__dirname, 'public', pathname);

    if (!filePath.startsWith(path.join(__dirname, 'public'))) {
      res.writeHead(403); res.end('Forbidden'); return;
    }

    fs.readFile(filePath, (err, data) => {
      if (err) { res.writeHead(404); res.end('Not found'); return; }
      res.writeHead(200, { 'Content-Type': mime(filePath) });
      res.end(data);
    });
    return;
  }

  res.writeHead(404); res.end('Not found');
});

const PORT = process.env.PORT || 3240;
if (loadModel()) console.log('Model loaded. Starting server...');
server.listen(PORT, () => console.log(`Server listening http://localhost:${PORT}`));
