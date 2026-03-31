const fs = require('fs');
const NeuralNetwork = require('./src/net');
const loader = require('./src/text_loader');
const modelIO = require('./src/model_io');

const modelPath = './models/interrogation_model.json';
const metaPath = './models/interrogation_meta.json';
if (!fs.existsSync(modelPath) || !fs.existsSync(metaPath)) {
  console.error('Model or metadata not found. Run `node train_interrogation.js` first to train and save the model.');
  process.exit(1);
}

const nn = modelIO.loadModel(modelPath, NeuralNetwork);
const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
const vocab = new Map(meta.vocab);

const inputText = process.argv.slice(2).join(' ');
if (!inputText) {
  console.error('Usage: node predict_interrogation.js "some question text"');
  process.exit(1);
}

const vec = loader.textToVector(inputText, vocab);
const out = nn.feedforward(vec)[0];
const label = out >= 0.5 ? 'yes' : 'no';
console.log(`${label} (prob=${out.toFixed(3)})`);
