const fs = require('fs');

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s]/g, '')
    .split(/\s+/)
    .filter(Boolean);
}

function buildVocab(texts, maxVocab = 1000) {
  const freq = new Map();
  for (const t of texts) {
    for (const w of tokenize(t)) {
      freq.set(w, (freq.get(w) || 0) + 1);
    }
  }
  const entries = Array.from(freq.entries()).sort((a, b) => b[1] - a[1]).slice(0, maxVocab);
  const vocab = new Map();
  entries.forEach(([w], i) => vocab.set(w, i));
  return vocab;
}

function textToVector(text, vocab) {
  const vec = Array.from({ length: vocab.size }, () => 0);
  for (const w of tokenize(text)) {
    const idx = vocab.get(w);
    if (idx !== undefined) vec[idx] += 1;
  }
  const sum = vec.reduce((s, v) => s + v, 0);
  if (sum > 0) return vec.map(v => v / sum);
  return vec;
}

function labelToArray(label) {
  const l = String(label).trim().toLowerCase();
  if (l === 'yes' || l === '1' || l === 'true') return [1];
  return [0];
}

function loadLabelPerLine(filePath, maxVocab = 1000) {
  const raw = fs.readFileSync(filePath, 'utf8');
  const lines = raw.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  const pairs = [];
  for (const line of lines) {
    const parts = line.split(/\t/);
    if (parts.length < 2) continue;
    const text = parts[0].trim();
    const label = parts[1].trim();
    pairs.push({ text, label });
  }
  const texts = pairs.map(p => p.text);
  const vocab = buildVocab(texts, maxVocab);
  const trainingData = pairs.map(p => [textToVector(p.text, vocab), labelToArray(p.label)]);
  return { trainingData, vocab };
}

module.exports = { loadLabelPerLine, tokenize, buildVocab, textToVector, labelToArray };
